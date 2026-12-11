import { GitBranch } from "lucide-react";

export function SiteFooter() {
  return (
    <footer className="bg-green-900 dark:bg-green-950 px-6 py-5 text-center text-sm text-green-100 flex gap-2 justify-center">
      Created with ❤ by Anjar |
      <a
        href="https://github.com/anjarmath/riset-unik"
        className="flex items-center gap-2 font-medium text-white hover:underline"
      >
        <GitBranch size="16" /> Go to repository
      </a>
    </footer>
  );
}
