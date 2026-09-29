"use client";

import { useEffect, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Status = "checking" | "connected" | "unreachable";

export default function Home() {
  const [status, setStatus] = useState<Status>("checking");

  useEffect(() => {
    const controller = new AbortController();

    fetch(`${API_URL}/health`, { signal: controller.signal })
      .then((res) => setStatus(res.ok ? "connected" : "unreachable"))
      .catch((err) => {
        if (err.name !== "AbortError") setStatus("unreachable");
      });

    return () => controller.abort();
  }, []);

  return (
    <main className="flex min-h-screen flex-col items-center justify-center gap-4 p-8">
      <h1 className="text-4xl font-light tracking-tight">EmoTune</h1>
      <p className="text-neutral-500">Backend: {status}</p>
    </main>
  );
}
