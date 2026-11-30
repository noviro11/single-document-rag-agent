// The model writes Markdown **bold**. Tiny renderer instead of a full Markdown library:
// split() with a capture group keeps the matches, so odd indexes are the bold parts.
// (Line breaks and "- " bullets already display fine thanks to CSS white-space: pre-wrap.)
export function renderText(text = "") {
  return text.split(/\*\*(.+?)\*\*/g).map((part, i) =>
    i % 2 === 1 ? <strong key={i}>{part}</strong> : part
  );
}
