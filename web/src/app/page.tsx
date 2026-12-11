import AnalyzeForm from "@/features/analyze/components/AnalyzeForm";

export default function Home() {
  return (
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
  );
}
