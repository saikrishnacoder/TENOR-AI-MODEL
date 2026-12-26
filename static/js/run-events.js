(() => {
  const timeline = document.querySelector("[data-events-url]");
  if (!timeline) return;

  const url = new URL(timeline.dataset.eventsUrl, window.location.href);
  url.searchParams.set("after", timeline.dataset.lastEventId);
  const interval = 10000;

  async function poll() {
    if (!document.hidden) {
      try {
        const response = await fetch(url, {
          headers: {Accept: "application/json"},
          cache: "no-store",
        });
        if ([401, 403, 404].includes(response.status)) return;
        if (response.ok && (await response.json()).length) {
          window.location.reload();
          return;
        }
      } catch {
        // Retry a temporary network or response error on the next poll.
      }
    }
    window.setTimeout(poll, interval);
  }

  window.setTimeout(poll, interval);
})();
