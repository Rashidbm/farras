"use client"

import { motion } from "framer-motion"
import { ClipboardPaste, ScanSearch, Target } from "lucide-react"

const steps = [
  {
    icon: ClipboardPaste,
    title: "الصق النص",
    description: "ادخل اي نص عربي تريد فحصه.",
    number: "1",
  },
  {
    icon: ScanSearch,
    title: "تحليل البصمة",
    description: "تحليل لغوي واحصائي متقدم باستخدام خصائص صرفية عربية.",
    number: "2",
  },
  {
    icon: Target,
    title: "النتيجة",
    description: "نسبة احتمال كون النص بشرياً او مولّداً بدقة تصل الى 93%.",
    number: "3",
  },
]

export function HowItWorks() {
  return (
    <section className="relative z-10 mx-auto w-full max-w-4xl px-4 py-24">
      <motion.h2
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-100px" }}
        transition={{ duration: 0.6 }}
        className="mb-14 text-center text-2xl font-normal md:text-3xl"
        style={{ color: "rgba(255,255,255,0.85)" }}
      >
        {"كيف يعمل"}
      </motion.h2>

      <div className="grid gap-6 md:grid-cols-3">
        {steps.map((step, index) => (
          <motion.div
            key={step.title}
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, margin: "-80px" }}
            transition={{ duration: 0.5, delay: index * 0.15 }}
            className="relative flex flex-col items-center gap-5 rounded-xl p-8 text-center"
            style={{
              background: "rgba(255,255,255,0.02)",
              backdropFilter: "blur(12px)",
              borderTop: "1px solid rgba(255,255,255,0.08)",
            }}
          >
            {/* Step number - top-right corner, very subtle */}
            <span
              className="pointer-events-none absolute top-4 right-5 select-none text-4xl font-bold"
              style={{ color: "rgba(255,255,255,0.08)" }}
            >
              {step.number}
            </span>
            <step.icon className="h-6 w-6" style={{ color: "rgba(255,255,255,0.6)" }} />
            <h3 className="text-lg font-normal" style={{ color: "rgba(255,255,255,0.85)" }}>{step.title}</h3>
            <p className="text-sm font-light leading-relaxed" style={{ color: "rgba(255,255,255,0.4)" }}>
              {step.description}
            </p>
          </motion.div>
        ))}
      </div>
    </section>
  )
}

export function AboutSection() {
  return (
    <section className="relative z-10 mx-auto w-full max-w-2xl px-4 py-16">
      {/* Divider */}
      <div
        className="mx-auto mb-12 h-px w-24"
        style={{ background: "linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent)" }}
      />

      <motion.div
        initial={{ opacity: 0, y: 20 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-80px" }}
        transition={{ duration: 0.6 }}
        className="text-center"
      >
        <p className="text-base font-light leading-loose" style={{ color: "rgba(255,255,255,0.55)" }}>
          {"فرّاس مبادرة مفتوحة المصدر تعتمد على التحليل الصرفي واللغوي للنصوص العربية لكشف المحتوى المولّد بالذكاء الاصطناعي. نسعى لحماية اصالة المحتوى العربي وتمكين الباحثين والمعلمين من ادوات تمييز موثوقة."}
        </p>
      </motion.div>
    </section>
  )
}
