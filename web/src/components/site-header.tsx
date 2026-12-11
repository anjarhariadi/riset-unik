import { ModeToggle } from "@/components/mode-toggle";
import AppIcon from "@public/icon.svg";
import AppIconDark from "@public/icon-dark.svg";
import Image from "next/image";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-50 border-b bg-card/70 backdrop-blur-sm">
      <div className="max-w-[960px] mx-auto h-16 px-6 flex items-center justify-between">
        <Image src={AppIcon} width={150} height={80} alt="RisetUnik" className="dark:hidden" />
        <Image src={AppIconDark} width={150} height={80} alt="RisetUnik" className="hidden dark:block" />
        <ModeToggle />
      </div>
    </header>
  );
}
