"use client"

import { useState, useCallback, useMemo } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Loader2, User, Cpu, X, AlertTriangle } from "lucide-react"
import { Client } from "@gradio/client"

// Gradio backend URL
const API_URL = process.env.NEXT_PUBLIC_API_URL || "https://Rashidbm-farras-ai-detector.hf.space"

interface AnalysisResult {
  humanScore: number
  aiScore: number
  isUncertain: boolean
}

interface GradioConfidence {
  label: string
  confidence: number
}

interface GradioLabel {
  label?: string
  confidences?: GradioConfidence[]
  [key: string]: unknown
}

function parseResult(prediction: GradioLabel): { humanScore: number; aiScore: number } {
  let humanScore = 0
  let aiScore = 0

  if (prediction.confidences && Array.isArray(prediction.confidences)) {
    for (const c of prediction.confidences) {
      if (c.label.includes("بشري")) humanScore = c.confidence * 100
      if (c.label.includes("اصطناعي")) aiScore = c.confidence * 100
    }
  } else {
    for (const [key, value] of Object.entries(prediction)) {
      if (key.includes("بشري")) humanScore = (value as number) * 100
      if (key.includes("اصطناعي")) aiScore = (value as number) * 100
    }
  }

  return { humanScore, aiScore }
}

// Cache the Gradio client connection
let clientPromise: Promise<Client> | null = null

function getClient(): Promise<Client> {
  if (!clientPromise) {
    clientPromise = Client.connect(API_URL).catch((err) => {
      clientPromise = null // Reset on failure so next call retries
      throw err
    })
  }
  return clientPromise
}

async function analyzeText(text: string): Promise<AnalysisResult> {
  const client = await getClient()

  // Try ensemble endpoint (new backend)
  try {
    const result = await client.predict("/predict_ensemble", { text })
    const prediction = (
      Array.isArray(result.data) ? result.data[0] : result.data
    ) as GradioLabel

    if (prediction) {
      const { humanScore, aiScore } = parseResult(prediction)
      if (humanScore > 0 || aiScore > 0) {
        const isUncertain = Math.max(humanScore, aiScore) < 65
        return { humanScore, aiScore, isUncertain }
      }
    }
  } catch {
    // Ensemble endpoint not available — try old dual-endpoint backend
  }

  // Fallback: old backend with separate XGBoost + AraBERT endpoints
  // Call both and combine client-side (55% XGBoost + 45% AraBERT)
  const W_XGB = 0.55
  const W_BERT = 0.45
  let xgbHuman = 0, xgbAi = 0, bertHuman = 0, bertAi = 0
  let hasXgb = false, hasBert = false

  try {
    const xgbResult = await client.predict("/predict_XGBoost", [text])
    const xgbPred = (Array.isArray(xgbResult.data) ? xgbResult.data[0] : xgbResult.data) as GradioLabel
    if (xgbPred) {
      const scores = parseResult(xgbPred)
      if (scores.humanScore > 0 || scores.aiScore > 0) {
        xgbHuman = scores.humanScore / 100
        xgbAi = scores.aiScore / 100
        hasXgb = true
      }
    }
  } catch { /* XGBoost failed */ }

  try {
    const bertResult = await client.predict("/predict_arabic", [text])
    const bertPred = (Array.isArray(bertResult.data) ? bertResult.data[0] : bertResult.data) as GradioLabel
    if (bertPred) {
      const scores = parseResult(bertPred)
      if (scores.humanScore > 0 || scores.aiScore > 0) {
        bertHuman = scores.humanScore / 100
        bertAi = scores.aiScore / 100
        hasBert = true
      }
    }
  } catch { /* BERT failed */ }

  let humanScore: number, aiScore: number

  if (hasXgb && hasBert) {
    humanScore = ((W_XGB * xgbHuman) + (W_BERT * bertHuman)) * 100
    aiScore = ((W_XGB * xgbAi) + (W_BERT * bertAi)) * 100
  } else if (hasXgb) {
    humanScore = xgbHuman * 100
    aiScore = xgbAi * 100
  } else if (hasBert) {
    humanScore = bertHuman * 100
    aiScore = bertAi * 100
  } else {
    throw new Error("تعذّر الاتصال بالنموذج. حاول مرة أخرى.")
  }

  const isUncertain = Math.max(humanScore, aiScore) < 65
  return { humanScore, aiScore, isUncertain }
}

export function TextAnalyzer() {
  const [text, setText] = useState("")
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [isScanning, setIsScanning] = useState(false)
  const [results, setResults] = useState<AnalysisResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const wordCount = useMemo(() => {
    const trimmed = text.trim()
    if (!trimmed) return 0
    return trimmed.split(/\s+/).length
  }, [text])

  const isMinWords = wordCount >= 15

  const handleAnalyze = useCallback(async () => {
    if (!text.trim() || !isMinWords || isAnalyzing) return
    setIsAnalyzing(true)
    setIsScanning(true)
    setResults(null)
    setError(null)

    // Scan animation runs for 1.5s
    setTimeout(() => setIsScanning(false), 1500)

    try {
      const result = await analyzeText(text)
      setResults(result)
    } catch (err) {
      console.error("Analysis failed:", err)
      setError("حدث خطأ في التحليل. تأكد من اتصالك بالإنترنت وحاول مرة أخرى.")
    } finally {
      setIsAnalyzing(false)
    }
  }, [text, isMinWords, isAnalyzing])

  const handleClear = useCallback(() => {
    setText("")
    setResults(null)
    setError(null)
    setIsAnalyzing(false)
    setIsScanning(false)
  }, [])

  return (
    <section className="relative z-10 mx-auto w-full max-w-3xl px-4 pb-8">
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.3, ease: "easeOut" }}
      >
        {/* Textarea container */}
        <div
          className="relative rounded-xl transition-all duration-700"
          style={{
            background: "rgba(255,255,255,0.03)",
            backdropFilter: "blur(12px)",
            ...(isAnalyzing ? { animation: "pulse-glow 2s ease-in-out infinite" } : {}),
          }}
        >
          {/* Scanning line */}
          <AnimatePresence>
            {isScanning && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="pointer-events-none absolute inset-0 z-10"
              >
                <div
                  className="scan-line-anim absolute inset-x-0 h-px"
                  style={{
                    background: "linear-gradient(90deg, transparent, rgba(255,255,255,0.6), transparent)",
                    boxShadow: "0 0 20px 4px rgba(255,255,255,0.15)",
                  }}
                />
              </motion.div>
            )}
          </AnimatePresence>

          {/* Clear button */}
          <AnimatePresence>
            {text.length > 0 && !isAnalyzing && (
              <motion.button
                initial={{ opacity: 0, scale: 0.8 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.8 }}
                transition={{ duration: 0.15 }}
                onClick={handleClear}
                className="group absolute top-3 left-3 z-20 flex h-7 w-7 items-center justify-center rounded-md transition-colors"
                aria-label="مسح النص"
                style={{
                  background: "rgba(255,255,255,0.06)",
                  color: "rgba(255,255,255,0.4)",
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = "rgba(255,255,255,0.12)"
                  e.currentTarget.style.color = "rgba(255,255,255,0.8)"
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = "rgba(255,255,255,0.06)"
                  e.currentTarget.style.color = "rgba(255,255,255,0.4)"
                }}
              >
                <X className="h-3.5 w-3.5" />
              </motion.button>
            )}
          </AnimatePresence>

          <textarea
            value={text}
            onChange={(e) => {
              setText(e.target.value)
              if (results) setResults(null)
              if (error) setError(null)
            }}
            placeholder="الصق النص هنا للتحليل..."
            className="min-h-[200px] w-full resize-none border-0 bg-transparent px-6 py-5 text-lg font-light leading-relaxed placeholder:text-foreground/25 focus:outline-none focus:ring-0 md:min-h-[260px] md:text-xl"
            style={{
              color: "rgba(255,255,255,0.85)",
              caretColor: "rgba(255,255,255,0.5)",
            }}
            dir="rtl"
            disabled={isAnalyzing}
          />

          {/* Live word counter */}
          <div className="flex items-center justify-between px-6 pb-4">
            <span
              className="text-xs font-light transition-colors duration-300"
              style={{ color: isMinWords ? "rgba(255,255,255,0.7)" : "rgba(255,255,255,0.3)" }}
            >
              {wordCount} {"كلمة"}
            </span>
            {!isMinWords && text.trim().length > 0 && (
              <motion.span
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="text-xs font-light"
                style={{ color: "rgba(255,255,255,0.4)" }}
              >
                {"ادخل 15 كلمة على الاقل"}
              </motion.span>
            )}
          </div>
        </div>

        {/* Analyze Button */}
        <div className="mt-6 flex justify-center">
          <button
            onClick={handleAnalyze}
            disabled={!isMinWords || isAnalyzing}
            className="group relative rounded-lg px-10 py-3.5 text-lg font-normal transition-all duration-300 disabled:cursor-not-allowed disabled:opacity-30"
            style={{
              background: "transparent",
              border: "1px solid rgba(255,255,255,0.2)",
              color: "#FFFFFF",
            }}
            onMouseEnter={(e) => {
              if (!e.currentTarget.disabled) {
                e.currentTarget.style.borderColor = "rgba(255,255,255,0.5)"
              }
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.borderColor = "rgba(255,255,255,0.2)"
            }}
          >
            {isAnalyzing ? (
              <span className="flex items-center gap-3">
                <Loader2 className="h-5 w-5 animate-spin" />
                {"جارٍ التحليل..."}
              </span>
            ) : (
              <span>{"تحليل البصمة"}</span>
            )}
          </button>
        </div>
      </motion.div>

      {/* Error */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="mt-6 flex items-center justify-center gap-2 text-sm"
            style={{ color: "#FBBF24" }}
            dir="rtl"
          >
            <AlertTriangle className="h-4 w-4" />
            <span>{error}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Results */}
      <AnimatePresence>
        {results && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            transition={{ duration: 0.5, ease: "easeOut" }}
            className="mt-8"
          >
            {results.isUncertain ? (
              <UncertainResult humanScore={results.humanScore} aiScore={results.aiScore} />
            ) : (
              <StackedResults humanScore={results.humanScore} aiScore={results.aiScore} />
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  )
}

function UncertainResult({ humanScore, aiScore }: { humanScore: number; aiScore: number }) {
  return (
    <div
      className="flex flex-col items-center gap-4 rounded-xl p-6"
      style={{ background: "rgba(255,255,255,0.03)", backdropFilter: "blur(12px)" }}
      dir="rtl"
    >
      <div className="flex items-center gap-2" style={{ color: "#FBBF24" }}>
        <AlertTriangle className="h-5 w-5" />
        <span className="text-sm font-normal">غير مؤكد — أدخل نصاً أطول للحصول على نتيجة أدق</span>
      </div>
      <div className="flex w-full items-center justify-center gap-8 text-xs" style={{ color: "rgba(255,255,255,0.4)" }}>
        <span>نص بشري: {Math.round(humanScore)}%</span>
        <span>ذكاء اصطناعي: {Math.round(aiScore)}%</span>
      </div>
    </div>
  )
}

function StackedResults({ humanScore, aiScore }: { humanScore: number; aiScore: number }) {
  const isHumanDominant = humanScore >= aiScore

  const dominant = {
    label: isHumanDominant ? "نص بشري" : "ذكاء اصطناعي",
    score: isHumanDominant ? humanScore : aiScore,
    color: isHumanDominant ? "#34D399" : "#EF4444",
    icon: isHumanDominant ? User : Cpu,
  }

  const secondary = {
    label: isHumanDominant ? "ذكاء اصطناعي" : "نص بشري",
    score: isHumanDominant ? aiScore : humanScore,
    color: isHumanDominant ? "#EF4444" : "#34D399",
    icon: isHumanDominant ? Cpu : User,
  }

  return (
    <div
      className="flex flex-col gap-5 rounded-xl p-6"
      style={{ background: "rgba(255,255,255,0.03)", backdropFilter: "blur(12px)" }}
    >
      {/* Dominant */}
      <div className="flex items-center gap-4" dir="rtl">
        <dominant.icon className="h-5 w-5 shrink-0" style={{ color: dominant.color }} />
        <div className="flex flex-1 items-center gap-4">
          <span className="text-sm font-normal shrink-0" style={{ color: "rgba(255,255,255,0.7)" }}>
            {dominant.label}
          </span>
          <div
            className="relative h-3 flex-1 overflow-hidden rounded-full"
            style={{ background: "rgba(255,255,255,0.05)", transform: "scaleX(-1)" }}
          >
            <motion.div
              initial={{ width: 0 }}
              animate={{ width: `${dominant.score}%` }}
              transition={{ duration: 1, ease: "easeOut" }}
              className="h-full rounded-full"
              style={{ background: dominant.color }}
            />
          </div>
          <span className="min-w-[4rem] text-left text-2xl font-bold tabular-nums" style={{ color: dominant.color }}>
            {`${Math.round(dominant.score)}%`}
          </span>
        </div>
      </div>

      {/* Secondary */}
      <div className="flex items-center gap-4" dir="rtl">
        <secondary.icon className="h-4 w-4 shrink-0" style={{ color: secondary.color, opacity: 0.5 }} />
        <div className="flex flex-1 items-center gap-4">
          <span className="text-xs font-light shrink-0" style={{ color: "rgba(255,255,255,0.4)" }}>
            {secondary.label}
          </span>
          <div
            className="relative h-1.5 flex-1 overflow-hidden rounded-full"
            style={{ background: "rgba(255,255,255,0.05)", transform: "scaleX(-1)" }}
          >
            <motion.div
              initial={{ width: 0 }}
              animate={{ width: `${secondary.score}%` }}
              transition={{ duration: 1, ease: "easeOut", delay: 0.2 }}
              className="h-full rounded-full"
              style={{ background: secondary.color, opacity: 0.6 }}
            />
          </div>
          <span className="min-w-[4rem] text-left text-sm font-normal tabular-nums" style={{ color: "rgba(255,255,255,0.35)" }}>
            {`${Math.round(secondary.score)}%`}
          </span>
        </div>
      </div>
    </div>
  )
}
