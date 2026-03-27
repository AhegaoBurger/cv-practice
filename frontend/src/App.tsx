export default function App() {
  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3">
        <h1 className="text-lg font-semibold tracking-tight">CV Practice System</h1>
        <span className="text-sm text-zinc-500">Loading...</span>
      </header>
      <main className="grid grid-cols-[1fr_320px] grid-rows-[1fr_200px] gap-4 p-4 h-[calc(100vh-57px)]">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900 flex items-center justify-center text-zinc-600">
          Camera Feed
        </div>
        <div className="flex flex-col gap-4">
          <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4">
            <h2 className="text-sm font-medium text-zinc-400 mb-3">Processor</h2>
            <p className="text-zinc-600 text-sm">Coming soon</p>
          </div>
          <div className="rounded-lg border border-zinc-800 bg-zinc-900 p-4 flex-1">
            <h2 className="text-sm font-medium text-zinc-400 mb-3">Robot State</h2>
            <p className="text-zinc-600 text-sm">Coming soon</p>
          </div>
        </div>
        <div className="col-span-2 rounded-lg border border-zinc-800 bg-zinc-900 p-4">
          <h2 className="text-sm font-medium text-zinc-400 mb-3">Gesture Log</h2>
          <p className="text-zinc-600 text-sm">Coming soon</p>
        </div>
      </main>
    </div>
  );
}
