import { Button } from "@/components/ui/button";
import { Loader2, Search } from "lucide-react";
import React from "react";

const CheckButton = ({
  loading,
  ...props
}: React.ComponentProps<typeof Button> & { loading: boolean }) => (
  <Button size="lg" className="h-11 px-6" {...props}>
    {loading ? <Loader2 className="animate-spin" /> : <Search />}
    Cek Keunikan
  </Button>
);

export default CheckButton;
