package dev.maxxing.github.network

import dev.maxxing.github.auth.TranslationBackend
import dev.maxxing.github.auth.TranslationPreferences
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.client.plugins.contentnegotiation.ContentNegotiation
import io.ktor.client.request.forms.FormDataContent
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.TextContent
import io.ktor.http.headersOf
import io.ktor.serialization.kotlinx.json.json
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LocalTranslationServiceTest {

    private fun createClient(engine: MockEngine): HttpClient = HttpClient(engine) {
        install(ContentNegotiation) {
            json(Json { ignoreUnknownKeys = true; isLenient = true; encodeDefaults = true })
        }
    }

    @Test
    fun buildPlamo3PromptFormatsExpectedPfml3Tags() {
        val prompt = LocalTranslationService.buildPlamo3Prompt("Hello world", "ja")
        assertEquals(
            "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>Hello world<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>",
            prompt
        )
    }

    @Test
    fun splitMarkdownSegmentsPreservesFencedCodeBlocks() {
        val md = """
            # Title

            Hello world.

            ```kotlin
            fun main() = println("keep me")
            ```

            Closing paragraph.
        """.trimIndent()

        val segments = LocalTranslationService.splitMarkdownSegments(md)
        assertEquals(3, segments.size)
        assertTrue(segments[0] is LocalTranslationService.MarkdownSegment.Prose)
        assertTrue(segments[1] is LocalTranslationService.MarkdownSegment.Verbatim)
        assertTrue((segments[1] as LocalTranslationService.MarkdownSegment.Verbatim).text.contains("println(\"keep me\")"))
        assertTrue(segments[2] is LocalTranslationService.MarkdownSegment.Prose)
    }

    @Test
    fun translateMarkdownViaOllamaPreservesCodeAndCachesResult() = runTest {
        var requestCount = 0
        val capturedPrompts = mutableListOf<String>()
        val engine = MockEngine { request ->
            requestCount++
            assertEquals("http://127.0.0.1:11434/api/generate", request.url.toString())
            val body = Json.parseToJsonElement((request.body as TextContent).text).jsonObject
            assertEquals("plamo-3-translate", body["model"]?.jsonPrimitive?.content)
            assertEquals(true, body["raw"]?.jsonPrimitive?.booleanOrNull)
            assertEquals(false, body["stream"]?.jsonPrimitive?.booleanOrNull)
            val prompt = body["prompt"]?.jsonPrimitive?.content.orEmpty()
            capturedPrompts += prompt
            val translated = if (prompt.contains("Hello world")) "こんにちは世界\n" else "終わり"
            respond(
                content = """{"response":${Json.encodeToString(translated)}}""",
                status = HttpStatusCode.OK,
                headers = headersOf(HttpHeaders.ContentType, "application/json")
            )
        }

        val service = LocalTranslationService(createClient(engine))
        val prefs = TranslationPreferences(
            enabled = true,
            backend = TranslationBackend.OLLAMA,
            baseUrl = "http://127.0.0.1:11434/",
            modelName = "plamo-3-translate",
            targetLanguage = "ja"
        )
        val input = "Hello world\n```kotlin\nval x = 1\n```\nThe end"

        val first = service.translateMarkdown(input, prefs).getOrThrow()
        assertTrue(first.contains("こんにちは世界"))
        assertTrue(first.contains("```kotlin\nval x = 1\n```"))
        assertTrue(first.contains("終わり"))
        assertEquals(2, requestCount)
        assertTrue(capturedPrompts.none { it.contains("val x = 1") })

        // Second call hits cache without extra HTTP requests
        val second = service.translateMarkdown(input, prefs).getOrThrow()
        assertEquals(first, second)
        assertEquals(2, requestCount)
    }

    @Test
    fun translateMarkdownViaLlamaCppCallsCompletionsEndpoint() = runTest {
        val engine = MockEngine { request ->
            assertEquals("http://127.0.0.1:8080/v1/completions", request.url.toString())
            respond(
                content = """{"choices":[{"text":"テスト結果"}]}""",
                status = HttpStatusCode.OK,
                headers = headersOf(HttpHeaders.ContentType, "application/json")
            )
        }

        val service = LocalTranslationService(createClient(engine))
        val prefs = TranslationPreferences(
            enabled = true,
            backend = TranslationBackend.LLAMA_CPP,
            baseUrl = "http://127.0.0.1:8080",
            modelName = "plamo-3-translate",
            targetLanguage = "ja"
        )

        val result = service.translateMarkdown("Test output", prefs).getOrThrow()
        assertEquals("テスト結果", result)
    }

    @Test
    fun checkConnectionValidatesSchemeAndReportsModels() = runTest {
        val engine = MockEngine { request ->
            assertEquals("http://127.0.0.1:11434/api/tags", request.url.toString())
            respond(
                content = """{"models":[{"name":"plamo-3-translate:latest"}]}""",
                status = HttpStatusCode.OK,
                headers = headersOf(HttpHeaders.ContentType, "application/json")
            )
        }
        val service = LocalTranslationService(createClient(engine))

        val bad = service.checkConnection(TranslationPreferences(backend = TranslationBackend.OLLAMA, baseUrl = "ftp://example.com"))
        assertFalse(bad.reachable)

        val ok = service.checkConnection(TranslationPreferences(backend = TranslationBackend.OLLAMA, baseUrl = "http://127.0.0.1:11434"))
        assertTrue(ok.reachable)
        assertEquals(listOf("plamo-3-translate:latest"), ok.availableModels)
    }

    @Test
    fun cleanPlamo3OutputTrimsStopTokens() {
        assertEquals(
            "こんにちは世界",
            OnDevicePlamoEngine.cleanPlamo3Output("  こんにちは世界<|plamo:tag|>extra")
        )
    }

    @Test
    fun googleTranslatePreservesUrlsAndTranslatesCodeComments() = runTest {
        val engine = MockEngine { request ->
            val q = (request.body as? FormDataContent)?.formData?.get("q").orEmpty()
            val translated = if (q.contains("Initialize app")) {
                "アプリを初期化"
            } else {
                "ドキュメントは __URL_0__ を参照"
            }
            respond(
                content = """[[[${Json.encodeToString(translated)},"orig",null,null,10]]]""",
                status = HttpStatusCode.OK,
                headers = headersOf(HttpHeaders.ContentType, "application/json")
            )
        }
        val service = LocalTranslationService(createClient(engine))
        val prefs = TranslationPreferences(
            enabled = true,
            backend = TranslationBackend.GOOGLE_TRANSLATE,
            targetLanguage = "ja"
        )
        val input = "See docs at https://example.com/docs\n```kotlin\n// Initialize app\nval x = 1\n```"
        val out = service.translateMarkdown(input, prefs).getOrThrow()

        assertTrue(out.contains("https://example.com/docs"))
        assertTrue(out.contains("// アプリを初期化"))
        assertTrue(out.contains("val x = 1"))
    }
}
