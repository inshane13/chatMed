/**
 * Hide Chainlit's empty user echo bubble on attachment-only sends.
 *
 * When a message carries files but no text, chainlit's UserMessage still
 * renders its rounded content box with nothing inside - the file chip is a
 * sibling rendered ABOVE it - leaving an empty pill under the attachment.
 * This observer hides such bubbles (and their row, so hover buttons don't
 * dangle) while never touching bubbles containing text or media.
 *
 * Selector notes (chainlit 2.x, verified against shipped sourcemaps):
 * the user bubble is the only element carrying BOTH `bg-accent` and
 * `rounded-3xl`; its row wrapper also carries `.group`.
 */
(function () {
  "use strict";

  var USER_BUBBLE = "div.bg-accent.rounded-3xl";
  var MEDIA = "img,video,audio,svg,pre,code,table";

  function sweep(root) {
    var bubbles = root.querySelectorAll(USER_BUBBLE);
    for (var i = 0; i < bubbles.length; i++) {
      var bubble = bubbles[i];
      if (bubble.dataset.cmEmptyChecked === "1") continue;
      bubble.dataset.cmEmptyChecked = "1";
      var empty =
        (bubble.innerText || "").trim() === "" &&
        !bubble.querySelector(MEDIA);
      if (empty) {
        var row = bubble.closest(".group") || bubble;
        row.style.setProperty("display", "none");
      }
    }
  }

  var scheduled = false;
  var obs = new MutationObserver(function () {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(function () {
      scheduled = false;
      sweep(document);
    });
  });

  function start() {
    sweep(document);
    obs.observe(document.body, { childList: true, subtree: true });
  }

  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start);
})();
