/** Splits an answer on [SOURCE n] markers and turns each into a clickable chip. */
export function renderAnswer(text: string) {
  const parts = text.split(/(\[SOURCE \d+\])/g);
  return parts.map((part, index) => {
    const match = part.match(/^\[SOURCE (\d+)\]$/);
    if (!match) return <span key={index}>{part}</span>;
    return (
      <span
        key={index}
        className="cite-chip"
        onClick={() => {
          const target = document.getElementById(`source-${match[1]}`);
          if (!target) return;
          target.closest("details")?.setAttribute("open", "");
          target.scrollIntoView({ behavior: "smooth", block: "center" });
          target.classList.add("src-flash");
          window.setTimeout(() => target.classList.remove("src-flash"), 1500);
        }}
        role="button"
        tabIndex={0}
      >
        {part}
      </span>
    );
  });
}
