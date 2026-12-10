import { ModeToggle } from "@/components/mode-toggle";
import AnalyzeForm from "@/features/analyze/components/AnalyzeForm";
import { AppIcon } from "@/lib/asset";
import { GitBranch } from "lucide-react";
import Image from "next/image";

export default function Home() {
  return (
    <div className="w-full min-h-screen flex flex-col">
      <header className="border-b bg-card">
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

      <footer className="border-t px-6 py-5 text-center text-sm text-muted-foreground flex gap-2 justify-center">
        Created with ❤ by Anjar |
        <a
          href="https://github.com/anjarmath/riset-unik"
          className=" flex items-center gap-2 "
        >
          <GitBranch size="16" /> Go to repository
        </a>
      </footer>
    </div>
  );
}
