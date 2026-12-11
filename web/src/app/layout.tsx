import type { Metadata } from "next";
import { Fraunces, JetBrains_Mono, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";
import { Toaster } from "@/components/ui/sonner";
import { ThemeProvider } from "@/provider/theme-provider";
import { TooltipProvider } from "@/components/ui/tooltip";
import { SiteHeader } from "@/components/site-header";
import { SiteFooter } from "@/components/site-footer";

const sans = Plus_Jakarta_Sans({
  variable: "--font-jakarta",
  subsets: ["latin"],
});

// h1–h3, applied in globals.css
const heading = Fraunces({
  variable: "--font-fraunces",
  subsets: ["latin"],
});

// scores and percentages only
const mono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "RisetUnik",
  description: "Biar ide penelitianmu nggak pasaran",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    // font variables live on <html>: Tailwind sets font-family there, so on <body> they'd be undefined
    <html
      lang="id"
      className={`${sans.variable} ${heading.variable} ${mono.variable}`}
      suppressHydrationWarning
    >
      <body className="antialiased">
        <ThemeProvider
          attribute="class"
          defaultTheme="system"
          enableSystem
          disableTransitionOnChange
        >
          <TooltipProvider>
            {/* overflow-clip: the tall hero glow must not stretch a short page past the footer */}
            <div className="relative isolate overflow-clip w-full min-h-screen flex flex-col">
              <div aria-hidden="true" className="hero-wash absolute inset-x-0 top-0 h-[64rem] -z-10" />
              <SiteHeader />
              {children}
              <SiteFooter />
            </div>
          </TooltipProvider>
          <Toaster richColors position="top-center" />
        </ThemeProvider>
      </body>
    </html>
  );
}
