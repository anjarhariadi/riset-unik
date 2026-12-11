import { ModeToggle } from "@/components/mode-toggle";
import AnalyzeForm from "@/features/analyze/components/AnalyzeForm";
import AppIcon from "@public/icon.svg";
import { GitBranch } from "lucide-react";
import Image from "next/image";

export default function Home() {
  // overflow-clip: the tall hero glow must not stretch a short page past the footer
  return (
    <div className="relative isolate overflow-clip w-full min-h-screen flex flex-col">
      <div aria-hidden="true" className="hero-wash absolute inset-x-0 top-0 h-[64rem] -z-10" />
      <header className="border-b bg-card/70 backdrop-blur-sm">
        <div className="max-w-[960px] mx-auto h-16 px-6 flex items-center justify-between">
          <Image src={AppIcon} width={150} height={80} alt="RisetUnik" />
          <ModeToggle />
        </div>
      </header>

      <main className="w-full max-w-[960px] mx-auto flex-1 flex flex-col gap-8 px-6 pt-12 pb-16">
        <div className="text-center flex flex-col gap-2">
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight">
            Biar ide penelitianmu nggak pasaran.
          </h1>
          <p className="text-muted-foreground">
            Cek seberapa mirip idemu dengan judul jurnal dari sumber
            terpercaya.
          </p>
        </div>

        <AnalyzeForm />
      </main>

      <footer className="bg-green-900 dark:bg-green-950 px-6 py-5 text-center text-sm text-green-100 flex gap-2 justify-center">
        Created with ❤ by Anjar |
        <a
          href="https://github.com/anjarmath/riset-unik"
          className="flex items-center gap-2 font-medium text-white hover:underline"
        >
          <GitBranch size="16" /> Go to repository
        </a>
      </footer>
    </div>
  );
}
