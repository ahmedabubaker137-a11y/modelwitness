import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "ModelWitness · Explanation audit",
  description: "Inspect the statistical evidence behind model explanations.",
};
export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
