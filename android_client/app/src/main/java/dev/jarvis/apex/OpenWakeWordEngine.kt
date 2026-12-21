package dev.jarvis.apex

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * Pure-Android openWakeWord ONNX pipeline (CPU, 0 MiB VRAM).
 *
 * Matches openWakeWord Python preprocessing bit-for-bit:
 * - Raw 16-bit PCM 80ms frame (1280 samples) cast directly to Float32 (NOT normalized to [-1, 1]).
 * - melspectrogram.onnx: [1, 1280] -> [1, 1, 5, 32], transform: x / 10f + 2f.
 * - Rolling 76-frame mel buffer -> embedding_model.onnx: [1, 76, 32, 1] -> [1, 1, 1, 96].
 * - Rolling 16-frame embedding buffer -> wakeword model: [1, 16, 96] -> [1, 1] probability.
 */
class OpenWakeWordEngine(assets: AssetManager) : Closeable {

    companion object {
        const val FRAME_SAMPLES = 1280
        private const val MEL_BINS = 32
        private const val MEL_WINDOW = 76
        private const val EMB_DIM = 96
        private const val EMB_WINDOW = 16
        private const val MAX_MEL_FRAMES = 120

        private const val MEL_MODEL = "melspectrogram.onnx"
        private const val EMB_MODEL = "embedding_model.onnx"
        private val WAKE_CANDIDATES = listOf("hey_june.onnx", "hey_jarvis_v0.1.onnx")
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var melSession: OrtSession? = null
    private var embSession: OrtSession? = null
    private var wakeSession: OrtSession? = null

    private var melInputName: String = "input"
    private var embInputName: String = "input_1"
    private var wakeInputName: String = "x.1"

    // Rolling melspectrogram frames (each FloatArray has MEL_BINS=32 elements)
    private val melBuffer = ArrayDeque<FloatArray>(MAX_MEL_FRAMES)
    // Rolling 96-dim speech embeddings
    private val embBuffer = ArrayDeque<FloatArray>(EMB_WINDOW + 2)

    val modelName: String
    val loaded: Boolean
    var loadError: String? = null
        private set

    init {
        var resolvedName = "unavailable"
        var ok = false
        try {
            val available = assets.list("")?.toSet() ?: emptySet()
            val wakeFile = WAKE_CANDIDATES.firstOrNull { it in available }
                ?: throw IllegalStateException("No wakeword ONNX model found in assets")

            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
                setInterOpNumThreads(1)
                setCPUArenaAllocator(false)
            }

            melSession = env.createSession(assets.open(MEL_MODEL).use { it.readBytes() }, opts)
            embSession = env.createSession(assets.open(EMB_MODEL).use { it.readBytes() }, opts)
            wakeSession = env.createSession(assets.open(wakeFile).use { it.readBytes() }, opts)

            melInputName = melSession!!.inputNames.first()
            embInputName = embSession!!.inputNames.first()
            wakeInputName = wakeSession!!.inputNames.first()

            resolvedName = wakeFile
            ok = true
        } catch (t: Throwable) {
            loadError = t.message ?: t::class.java.simpleName
            close()
        }
        modelName = resolvedName
        loaded = ok
    }

    @Synchronized
    fun reset() {
        melBuffer.clear()
        embBuffer.clear()
    }

    /**
     * Feed 1280 raw int16 PCM samples (80 ms @ 16 kHz) and return wake probability [0f..1f].
     */
    @Synchronized
    fun predictFrame(pcm16: ShortArray): Float {
        val mSess = melSession ?: return 0f
        val eSess = embSession ?: return 0f
        val wSess = wakeSession ?: return 0f
        if (pcm16.size < FRAME_SAMPLES) return 0f

        val floatAudio = FloatArray(FRAME_SAMPLES) { idx -> pcm16[idx].toFloat() }

        // 1. Melspectrogram [1, 1280] -> [1, 1, 5, 32]
        val melFrames = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(floatAudio),
            longArrayOf(1, FRAME_SAMPLES.toLong())
        ).use { inTensor ->
            mSess.run(mapOf(melInputName to inTensor)).use { result ->
                val raw = result[0].value
                extractMelFrames(raw)
            }
        }

        for (frame in melFrames) {
            melBuffer.addLast(frame)
            while (melBuffer.size > MAX_MEL_FRAMES) {
                melBuffer.removeFirst()
            }
        }

        if (melBuffer.size < MEL_WINDOW) return 0f

        // 2. Embedding [1, 76, 32, 1] -> [1, 1, 1, 96]
        val embInput = FloatArray(MEL_WINDOW * MEL_BINS)
        val startIdx = melBuffer.size - MEL_WINDOW
        var cursor = 0
        for (i in startIdx until melBuffer.size) {
            val row = melBuffer[i]
            System.arraycopy(row, 0, embInput, cursor, MEL_BINS)
            cursor += MEL_BINS
        }

        val embedding = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(embInput),
            longArrayOf(1, MEL_WINDOW.toLong(), MEL_BINS.toLong(), 1)
        ).use { inTensor ->
            eSess.run(mapOf(embInputName to inTensor)).use { result ->
                flattenFloats(result[0].value, EMB_DIM)
            }
        }

        embBuffer.addLast(embedding)
        while (embBuffer.size > EMB_WINDOW) {
            embBuffer.removeFirst()
        }

        if (embBuffer.size < EMB_WINDOW) return 0f

        // 3. Wakeword classifier [1, 16, 96] -> [1, 1]
        val wakeInput = FloatArray(EMB_WINDOW * EMB_DIM)
        var wCursor = 0
        for (emb in embBuffer) {
            System.arraycopy(emb, 0, wakeInput, wCursor, EMB_DIM)
            wCursor += EMB_DIM
        }

        return OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(wakeInput),
            longArrayOf(1, EMB_WINDOW.toLong(), EMB_DIM.toLong())
        ).use { inTensor ->
            wSess.run(mapOf(wakeInputName to inTensor)).use { result ->
                val out = flattenFloats(result[0].value, 1)
                out[0].coerceIn(0f, 1f)
            }
        }
    }

    private fun extractMelFrames(raw: Any?): List<FloatArray> {
        val flat = ArrayList<Float>(5 * MEL_BINS)
        collectFloats(raw, flat)
        val frames = flat.size / MEL_BINS
        val out = ArrayList<FloatArray>(frames)
        for (f in 0 until frames) {
            val row = FloatArray(MEL_BINS) { b ->
                flat[f * MEL_BINS + b] / 10.0f + 2.0f
            }
            out.add(row)
        }
        return out
    }

    private fun flattenFloats(raw: Any?, expected: Int): FloatArray {
        val flat = ArrayList<Float>(expected)
        collectFloats(raw, flat)
        val out = FloatArray(expected)
        val n = min(flat.size, expected)
        for (i in 0 until n) out[i] = flat[i]
        return out
    }

    private fun collectFloats(node: Any?, out: MutableList<Float>) {
        when (node) {
            is FloatArray -> for (v in node) out.add(v)
            is Array<*> -> for (child in node) collectFloats(child, out)
            is Float -> out.add(node)
        }
    }

    override fun close() {
        try { melSession?.close() } catch (_: Exception) {}
        try { embSession?.close() } catch (_: Exception) {}
        try { wakeSession?.close() } catch (_: Exception) {}
        melSession = null
        embSession = null
        wakeSession = null
    }
}
