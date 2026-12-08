package dev.maxxing.github.network

import dev.maxxing.github.auth.TranslationBackend
import dev.maxxing.github.auth.TranslationPreferences
import io.ktor.client.HttpClient
import io.ktor.client.call.body
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.http.ContentType
import io.ktor.http.Url
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * Client for translating GitHub content (READMEs, descriptions, issues, comments, releases)
 * using a local PLaMo-2-Translate model hosted via Ollama or llama.cpp (`llama-server`).
 */
class LocalTranslationService(
    private val httpClient: HttpClient = createDefaultTranslationHttpClient()
) {
    private val cacheMutex = Mutex()
    private val cache = LinkedHashMap<String, String>(MAX_CACHE_ENTRIES)

    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        encodeDefaults = true
    }

    data class ConnectionCheckResult(
        val reachable: Boolean,
        val detail: String,
        val availableModels: List<String> = emptyList()
    )

    suspend fun checkConnection(prefs: TranslationPreferences): ConnectionCheckResult {
        val baseUrl = normalizeBaseUrl(prefs.baseUrl)
            ?: return ConnectionCheckResult(false, "Invalid server URL (must start with http:// or https://)")
        return try {
            when (prefs.backend) {
                TranslationBackend.OLLAMA -> {
                    val res = httpClient.get("$baseUrl/api/tags")
                    if (!res.status.isSuccess()) {
                        return ConnectionCheckResult(false, "HTTP ${res.status.value}")
                    }
                    val root = json.parseToJsonElement(res.body<String>()).jsonObject
                    val models = root["models"]?.jsonArray.orEmpty()
                        .mapNotNull { it.jsonObject["name"]?.jsonPrimitive?.content }
                    val configured = prefs.modelName.trim()
                    val matched = configured.isNotEmpty() && models.any {
                        it.equals(configured, ignoreCase = true) ||
                            it.substringBefore(':').equals(configured, ignoreCase = true)
                    }
                    val summary = if (matched) {
                        "Ollama OK ($configured)"
                    } else if (models.isNotEmpty()) {
                        "Ollama OK (${models.size} models)"
                    } else {
                        "Ollama OK"
                    }
                    ConnectionCheckResult(true, summary, models)
                }

                TranslationBackend.LLAMA_CPP -> {
                    val healthRes = runCatching { httpClient.get("$baseUrl/health") }.getOrNull()
                    if (healthRes != null && healthRes.status.isSuccess()) {
                        return ConnectionCheckResult(true, "llama.cpp OK")
                    }
                    val modelsRes = httpClient.get("$baseUrl/v1/models")
                    if (modelsRes.status.isSuccess()) {
                        ConnectionCheckResult(true, "llama.cpp OK")
                    } else {
                        ConnectionCheckResult(false, "HTTP ${modelsRes.status.value}")
                    }
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            ConnectionCheckResult(false, e.message ?: "Connection failed")
        }
    }

    /**
     * Translates plain text or Markdown using the configured local PLaMo-2-Translate server.
     * Fenced code blocks are preserved verbatim and long documents are chunked on paragraph boundaries.
     */
    suspend fun translateMarkdown(
        content: String,
        prefs: TranslationPreferences
    ): Result<String> {
        if (content.isBlank()) return Result.success(content)
        val baseUrl = normalizeBaseUrl(prefs.baseUrl)
            ?: return Result.failure(IllegalArgumentException("Invalid translation server URL"))
        val model = prefs.modelName.trim().ifBlank { TranslationPreferences.DEFAULT_MODEL_NAME }
        val targetLang = normalizeLanguageName(prefs.targetLanguage)
        val cacheKey = "${prefs.backend.name}|$baseUrl|$model|$targetLang|${content.hashCode()}|${content.length}"

        cacheMutex.withLock {
            cache[cacheKey]?.let { return Result.success(it) }
        }

        return try {
            val segments = splitMarkdownSegments(content)
            val translated = buildString(content.length) {
                for (segment in segments) {
                    when (segment) {
                        is MarkdownSegment.Verbatim -> append(segment.text)
                        is MarkdownSegment.Prose -> {
                            val chunks = chunkProse(segment.text, MAX_CHUNK_CHARS)
                            chunks.forEachIndexed { idx, chunk ->
                                if (idx > 0) append("\n\n")
                                if (!hasTranslatableText(chunk)) {
                                    append(chunk)
                                } else {
                                    val sourceLang = detectSourceLanguage(chunk, targetLang)
                                    val out = requestTranslation(
                                        baseUrl = baseUrl,
                                        backend = prefs.backend,
                                        model = model,
                                        text = chunk,
                                        sourceLang = sourceLang,
                                        targetLang = targetLang
                                    )
                                    append(out)
                                }
                            }
                        }
                    }
                }
            }
            cacheMutex.withLock {
                if (cache.size >= MAX_CACHE_ENTRIES) {
                    val oldest = cache.entries.firstOrNull()?.key
                    if (oldest != null) cache.remove(oldest)
                }
                cache[cacheKey] = translated
            }
            Result.success(translated)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    suspend fun clearCache() {
        cacheMutex.withLock { cache.clear() }
    }

    private suspend fun requestTranslation(
        baseUrl: String,
        backend: TranslationBackend,
        model: String,
        text: String,
        sourceLang: String,
        targetLang: String
    ): String {
        val prompt = buildPlamoPrompt(text, sourceLang, targetLang)
        val maxTokens = adaptiveMaxTokens(text)
        return when (backend) {
            TranslationBackend.OLLAMA -> {
                val res = httpClient.post("$baseUrl/api/generate") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        OllamaGenerateRequest(
                            model = model,
                            prompt = prompt,
                            raw = true,
                            stream = false,
                            options = OllamaGenerateOptions(
                                temperature = 0.0,
                                numPredict = maxTokens,
                                stop = PLAMO_STOP_TOKENS
                            )
                        )
                    )
                }
                if (!res.status.isSuccess()) {
                    throw GitHubApiException(res.status.value, "Ollama translation failed (${res.status.value})")
                }
                val parsed = json.decodeFromString<OllamaGenerateResponse>(res.body())
                parsed.response.trim().ifBlank { text }
            }

            TranslationBackend.LLAMA_CPP -> {
                val res = httpClient.post("$baseUrl/v1/completions") {
                    contentType(ContentType.Application.Json)
                    setBody(
                        LlamaCppCompletionRequest(
                            model = model,
                            prompt = prompt,
                            temperature = 0.0,
                            maxTokens = maxTokens,
                            stop = PLAMO_STOP_TOKENS,
                            stream = false
                        )
                    )
                }
                if (!res.status.isSuccess()) {
                    throw GitHubApiException(res.status.value, "llama.cpp translation failed (${res.status.value})")
                }
                val parsed = json.decodeFromString<LlamaCppCompletionResponse>(res.body())
                parsed.choices.firstOrNull()?.text?.trim()?.ifBlank { text } ?: text
            }
        }
    }

    @Serializable
    private data class OllamaGenerateOptions(
        val temperature: Double = 0.0,
        @SerialName("num_predict") val numPredict: Int = 512,
        val stop: List<String> = PLAMO_STOP_TOKENS
    )

    @Serializable
    private data class OllamaGenerateRequest(
        val model: String,
        val prompt: String,
        val raw: Boolean = true,
        val stream: Boolean = false,
        val options: OllamaGenerateOptions = OllamaGenerateOptions()
    )

    @Serializable
    private data class OllamaGenerateResponse(
        val response: String = ""
    )

    @Serializable
    private data class LlamaCppCompletionRequest(
        val model: String,
        val prompt: String,
        val temperature: Double = 0.0,
        @SerialName("max_tokens") val maxTokens: Int = 512,
        val stop: List<String> = PLAMO_STOP_TOKENS,
        val stream: Boolean = false
    )

    @Serializable
    private data class LlamaCppChoice(
        val text: String = ""
    )

    @Serializable
    private data class LlamaCppCompletionResponse(
        val choices: List<LlamaCppChoice> = emptyList()
    )

    internal sealed interface MarkdownSegment {
        data class Verbatim(val text: String) : MarkdownSegment
        data class Prose(val text: String) : MarkdownSegment
    }

    companion object {
        private const val MAX_CACHE_ENTRIES = 128
        internal const val MAX_CHUNK_CHARS = 1200
        private const val MAX_OUTPUT_TOKENS = 2048
        internal val PLAMO_STOP_TOKENS = listOf("<|plamo:op|>")

        internal fun createDefaultTranslationHttpClient(): HttpClient = createDefaultPlatformHttpClient {
            install(ContentNegotiation) {
                json(Json { ignoreUnknownKeys = true; isLenient = true; encodeDefaults = true })
            }
            install(HttpTimeout) {
                connectTimeoutMillis = 10_000L
                requestTimeoutMillis = 120_000L
                socketTimeoutMillis = 120_000L
            }
        }

        internal fun normalizeBaseUrl(raw: String): String? {
            val trimmed = raw.trim().trimEnd('/')
            if (trimmed.isBlank()) return null
            val parsed = runCatching { Url(trimmed) }.getOrNull() ?: return null
            val scheme = parsed.protocol.name.lowercase()
            if (scheme != "http" && scheme != "https") return null
            if (parsed.host.isBlank()) return null
            return trimmed
        }

        internal fun normalizeLanguageName(lang: String): String = when (lang.trim().lowercase()) {
            "ja", "japanese", "日本語" -> "Japanese"
            "en", "english", "英語" -> "English"
            else -> lang.trim().ifBlank { TranslationPreferences.DEFAULT_TARGET_LANGUAGE }
        }

        internal fun buildPlamoPrompt(text: String, sourceLang: String, targetLang: String): String {
            val src = normalizeLanguageName(sourceLang)
            val tgt = normalizeLanguageName(targetLang)
            return buildString {
                append("<|plamo:op|>dataset\n")
                append("translation\n")
                append("<|plamo:op|>input lang=")
                append(src)
                append('\n')
                append(text.trim())
                append('\n')
                append("<|plamo:op|>output lang=")
                append(tgt)
                append('\n')
            }
        }

        internal fun detectSourceLanguage(text: String, targetLang: String): String {
            var kanaCount = 0
            var nonWhitespace = 0
            for (ch in text) {
                if (ch.isWhitespace()) continue
                nonWhitespace++
                if (ch in '\u3040'..'\u309F' || ch in '\u30A0'..'\u30FF') {
                    kanaCount++
                }
            }
            val isJapanese = nonWhitespace > 0 && (kanaCount.toDouble() / nonWhitespace) >= 0.12
            return if (isJapanese) {
                if (targetLang.equals("Japanese", ignoreCase = true)) "English" else "Japanese"
            } else {
                "English"
            }
        }

        internal fun adaptiveMaxTokens(text: String): Int {
            val n = text.trim().length.coerceAtLeast(1)
            return (n * 2 + 64).coerceIn(96, MAX_OUTPUT_TOKENS)
        }

        internal fun hasTranslatableText(text: String): Boolean {
            val stripped = text
                .replace(Regex("!\\[[^\\]]*]\\([^)]*\\)"), "")
                .replace(Regex("https?://\\S+"), "")
                .trim()
            return stripped.any { it.isLetter() }
        }

        /**
         * Splits Markdown into alternating prose and verbatim fenced code block segments
         * so code blocks are never altered by the translation model.
         */
        internal fun splitMarkdownSegments(markdown: String): List<MarkdownSegment> {
            val lines = markdown.split('\n')
            val segments = mutableListOf<MarkdownSegment>()
            val buffer = StringBuilder()
            var inFence = false
            var fenceChar = '`'
            var fenceLen = 0

            fun flush(asVerbatim: Boolean) {
                if (buffer.isEmpty()) return
                val text = buffer.toString()
                buffer.setLength(0)
                segments += if (asVerbatim) MarkdownSegment.Verbatim(text) else MarkdownSegment.Prose(text)
            }

            lines.forEachIndexed { idx, line ->
                val trimmed = line.trimStart()
                val suffix = if (idx < lines.lastIndex) "\n" else ""
                if (!inFence) {
                    val match = FENCE_OPEN_REGEX.matchEntire(trimmed)
                    if (match != null) {
                        flush(asVerbatim = false)
                        inFence = true
                        val marker = match.groupValues[1]
                        fenceChar = marker[0]
                        fenceLen = marker.length
                        buffer.append(line).append(suffix)
                    } else {
                        buffer.append(line).append(suffix)
                    }
                } else {
                    buffer.append(line).append(suffix)
                    val isClose = trimmed.isNotEmpty() &&
                        trimmed.all { it == fenceChar || it == ' ' || it == '\t' } &&
                        trimmed.count { it == fenceChar } >= fenceLen &&
                        trimmed.trimEnd().all { it == fenceChar }
                    if (isClose) {
                        flush(asVerbatim = true)
                        inFence = false
                    }
                }
            }
            flush(asVerbatim = inFence)
            return segments
        }

        internal fun chunkProse(text: String, maxChars: Int = MAX_CHUNK_CHARS): List<String> {
            if (text.length <= maxChars) return listOf(text)
            val paragraphs = text.split("\n\n")
            val chunks = mutableListOf<String>()
            val current = StringBuilder()

            for (para in paragraphs) {
                if (current.isNotEmpty() && current.length + 2 + para.length > maxChars) {
                    chunks += current.toString()
                    current.setLength(0)
                }
                if (para.length > maxChars) {
                    if (current.isNotEmpty()) {
                        chunks += current.toString()
                        current.setLength(0)
                    }
                    // Split oversized paragraph by single newlines if possible
                    val lines = para.split('\n')
                    val lineBuf = StringBuilder()
                    for (line in lines) {
                        if (lineBuf.isNotEmpty() && lineBuf.length + 1 + line.length > maxChars) {
                            chunks += lineBuf.toString()
                            lineBuf.setLength(0)
                        }
                        if (lineBuf.isNotEmpty()) lineBuf.append('\n')
                        lineBuf.append(line)
                    }
                    if (lineBuf.isNotEmpty()) chunks += lineBuf.toString()
                } else {
                    if (current.isNotEmpty()) current.append("\n\n")
                    current.append(para)
                }
            }
            if (current.isNotEmpty()) chunks += current.toString()
            return chunks
        }

        private val FENCE_OPEN_REGEX = Regex("""^(`{3,}|~{3,}).*""")
    }
}
