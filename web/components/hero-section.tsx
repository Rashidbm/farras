"use client"

import { motion } from "framer-motion"

export function HeroSection() {
  return (
    <section className="relative z-10 flex flex-col items-center gap-6 px-4 pt-28 pb-10 md:pt-40 md:pb-14">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, ease: "easeOut" }}
        className="flex flex-col items-center gap-5 text-center"
      >
        {/* Logo - pure white, no effects */}
        <div style={{ overflow: "visible" }}>
          <h1
            className="text-6xl font-bold tracking-tight text-[#FFFFFF] md:text-8xl"
            style={{
              lineHeight: 1.6,
              paddingTop: "0.2em",
              paddingBottom: "0.3em",
              overflow: "visible",
            }}
          >
            {"فرّاس"}
          </h1>
        </div>

        {/* Tagline */}
        <p className="max-w-xl text-lg font-light leading-relaxed md:text-xl" style={{ color: "rgba(255,255,255,0.7)" }}>
          {"كاشف النصوص المولّدة بالذكاء الاصطناعي"}
        </p>

        {/* Meaning */}
        <p className="max-w-md text-sm font-light leading-relaxed" style={{ color: "rgba(255,255,255,0.4)" }}>
          {"الفراسة: دقة التمييز، وكشف خبايا النصوص"}
        </p>
      </motion.div>

      {/* Separator line - static, no animation */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.6, duration: 0.8 }}
        className="mt-2 h-px w-48 md:w-64"
        style={{
          background: "linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent)",
        }}
      />
    </section>
  )
}
