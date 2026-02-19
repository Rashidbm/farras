import { HeroSection } from "@/components/hero-section"
import { TextAnalyzer } from "@/components/text-analyzer"
import { HowItWorks, AboutSection } from "@/components/why-farras"
import { SiteFooter } from "@/components/site-footer"

export default function Home() {
  return (
    <main className="relative min-h-screen">
      <HeroSection />
      <TextAnalyzer />
      <HowItWorks />
      <AboutSection />
      <SiteFooter />
    </main>
  )
}
