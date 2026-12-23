import { api } from "./api.js";
import { setBusy, toast } from "./ui.js";

// Fetch through the authenticated API client so credentials stay out of URLs.
export async function downloadExport(button, path, query, filename) {
  if (button.disabled) return;
  setBusy(button, true, "Downloading…");
  try {
    const blob = await api(path, { query, responseType: "blob", headers: { Accept: "*/*" } });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    try {
      link.href = url;
      link.download = filename;
      link.hidden = true;
      document.body.appendChild(link);
      link.click();
    } finally {
      link.remove();
      // Let the browser start reading the download before releasing its URL.
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  } catch (err) {
    toast("Download failed", { tone: "error", sub: err.message });
  } finally {
    setBusy(button, false);
  }
}
