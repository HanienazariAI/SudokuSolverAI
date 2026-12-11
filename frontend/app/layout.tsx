import type { Metadata } from "next";
import type { ReactNode } from "react";
import "@fontsource-variable/inter";
import "./globals.css";

export const metadata: Metadata = {
  title: "Sudoku Solver AI",
  description: "Solve Sudoku puzzles and explore each step of the solution.",
  icons: { icon: "/brain-reference.jpg" },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
