/**
 * chatmed frontend tweaks
 *
 * 1. Hide empty user echo bubbles on attachment-only sends (the empty pill
 *    under the file chip) and bubbles for hidden `/cm*` library commands.
 * 2. Read the server-pushed library snapshot (assistant message whose content
 *    begins `CM_LIBRARY_PAYLOAD:`), hide that bubble, and render a small
 *    document library panel into the sidebar.
 *
 * The panel's actions use one of two transports:
 *   - signed-in sessions: the authenticated HTTP API (`/api/library/*`)
 *   - anonymous sessions: hidden `/cm*` composer commands handled in app.py
 * The transport is decided by the server (`signed_in` in the payload).
 *
 * Selector notes (chainlit "yan" build, verified against bundled sources):
 * the user bubble is the only element carrying both `bg-accent` and
 * `rounded-3xl`; assistan rows render as `div.ai-message`; the shadcn
 * sidebar root is `[data-sidebar="sidebar"]` with a scrollable
 * `[data-sidebar="content"]` region.
 */
(function () {
  "use strict";

  var MARKER = "CM_LIBRARY_PAYLOAD:";
  var USER_BUBBLE = "div.bg-accent.rounded-3xl";
  var MEDIA = "img,video,audio,svg,pre,code,table";

  /* ---------- 1. hiding bubbles (empty + /cm commands) ---------- */

  function sweepBubbles(root) {
    var bubbles = root.querySelectorAll(USER_BUBBLE);
    for (var i = 0; i < bubbles.length; i++) {
      var bubble = bubbles[i];
      if (bubble.dataset.cmBubbleChecked === "1") continue;
      bubble.dataset.cmBubbleChecked = "1";
      var text = (bubble.innerText || "").trim();
      var empty = text === "" && !bubble.querySelector(MEDIA);
      var hiddenCommand = text.indexOf("/cm") === 0;
      if (empty || hiddenCommand) {
        var row = bubble.closest(".group") || bubble;
        row.style.setProperty("display", "none");
        var step = bubble.closest(".step.py-2");
        if (step) step.style.setProperty("display", "none");
      }
    }
  }

  /* ---------- 2. library panel ---------- */

  function ensureShell() {
    var el = document.getElementById("cm-library");
    if (el) return el;
    el = document.createElement("div");
    el.id = "cm-library";
    var host =
      document.querySelector('[data-sidebar="content"]') ||
      document.querySelector('[data-sidebar="sidebar"]');
    if (host) host.appendChild(el);
    else el.style.setProperty("display", "none");
    return el;
  }

  function mkEl(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function mkBtn(label, action, id) {
    var b = mkEl("button", "cm-lib-btn", label);
    b.type = "button";
    b.dataset.cmAction = action;
    b.dataset.cmId = id;
    return b;
  }

  function docRow(d) {
    var row = mkEl("div", "cm-lib-doc");
    row.dataset.cmName = d.filename;
    var head = mkEl("div", "cm-lib-doc-head");
    var nm = mkEl("span", "cm-lib-doc-name", d.filename);
    nm.title = d.filename;
    head.appendChild(nm);
    row.appendChild(head);
    row.appendChild(
      mkEl(
        "div",
        "cm-lib-doc-meta",
        d.chunks + (d.chunks === 1 ? " chunk" : " chunks")
      )
    );
    var acts = mkEl("div", "cm-lib-doc-actions");
    acts.appendChild(mkBtn("Rename", "docrename", d.doc_id));
    acts.appendChild(mkBtn("Delete", "docdelete", d.doc_id));
    row.appendChild(acts);
    return row;
  }

  function threadRow(t) {
    var row = mkEl("div", "cm-lib-doc cm-lib-thread");
    row.dataset.cmName = "";
    row.appendChild(
      mkEl("div", "cm-lib-doc-head", (t.name || "").trim() || "Chat")
    );
    if (t.updated_at) {
      row.appendChild(mkEl("div", "cm-lib-doc-meta", "Deleted " + t.updated_at));
    }
    var acts = mkEl("div", "cm-lib-doc-actions");
    acts.appendChild(mkBtn("Restore", "threadrestore", t.id));
    row.appendChild(acts);
    return row;
  }

  function renderLibrary(payload) {
    var shell = ensureShell();
    shell.dataset.transport = payload.signed_in ? "api" : "composer";
    shell.innerHTML = "";

    var title = mkEl("div", "cm-lib-title", "Documents");
    title.appendChild(mkEl("span", "cm-lib-count", String((payload.docs || []).length)));
    shell.appendChild(title);

    var docs = (payload.docs || []).filter(function (d) {
      return !d.deleted;
    });
    if (!docs.length) {
      shell.appendChild(mkEl("div", "cm-lib-empty", "No documents yet."));
    } else {
      docs.forEach(function (d) {
        shell.appendChild(docRow(d));
      });
    }

    var threads = payload.deleted_threads || [];
    if (threads.length) {
      shell.appendChild(mkEl("div", "cm-lib-section", "Deleted chats"));
      threads.forEach(function (t) {
        shell.appendChild(threadRow(t));
      });
    }
  }

  function refreshLibrary() {
    fetch("/api/library")
      .then(function (r) {
        if (!r.ok) throw new Error("library fetch failed");
        return r.json();
      })
      .then(renderLibrary)
      .catch(function () {});
  }

  function apiAction(action, id, name) {
    var url, opts;
    if (action === "docrename") {
      url = "/api/library/" + encodeURIComponent(id) + "/rename";
      opts = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name }),
      };
    } else if (action === "docdelete") {
      url = "/api/library/" + encodeURIComponent(id) + "/delete";
      opts = { method: "POST" };
    } else if (action === "docrestore") {
      url = "/api/library/" + encodeURIComponent(id) + "/restore";
      opts = { method: "POST" };
    } else {
      url = "/api/library/threads/" + encodeURIComponent(id) + "/restore";
      opts = { method: "POST" };
    }
    fetch(url, opts)
      .then(function (r) {
        if (r.ok) refreshLibrary();
      })
      .catch(function () {});
  }

  function composerAction(action, id, name) {
    var cmd;
    if (action === "docdelete") cmd = "/cmdelete " + id;
    else if (action === "docrestore") cmd = "/cmrestore " + id;
    else if (action === "docrename") cmd = "/cmrename " + id + " :: " + name;
    else cmd = "/cmthreadrestore " + id;
    if (cmd) sendComposer(cmd);
  }

  /* Drive Chainlit's controlled composer as an anonymous user. `#chat-submit`
     is the send button (bundle source); the textarea is React-controlled, so
     the native value setter + bubbling `input` event updates its state before
     we click send. */
  function sendComposer(text) {
    var ta = null;
    var texts = document.querySelectorAll("textarea");
    for (var i = 0; i < texts.length; i++) {
      var r = texts[i].getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        ta = texts[i];
        break;
      }
    }
    if (!ta) return;
    var setter =
      Object.getOwnPropertyDescriptor(
        window.HTMLTextAreaElement.prototype,
        "value"
      ).set;
    setter.call(ta, text);
    ta.dispatchEvent(new Event("input", { bubbles: true }));
    var attempts = 0;
    var trySend = function () {
      attempts += 1;
      var btn = document.querySelector("#chat-submit");
      if (btn && attempts < 50) {
        btn.click();
      } else if (attempts < 50) {
        setTimeout(trySend, 120);
      }
    };
    setTimeout(trySend, 120);
  }

  function handleMarker(ai) {
    if (ai.dataset.cmParsed === "1") return;
    // Read from the content wrapper only: ai.textContent would include the
    // avatar's alt text ("Avatar for MedAssist") prepended to every row, so
    // a startsWith(marker) check on the whole row silently fails.
    var content =
      ai.querySelector(".flex.flex-col.items-start") || ai;
    var t = (content.textContent || "").trim();
    if (t.indexOf(MARKER) !== 0) return;
    var payload;
    try {
      payload = JSON.parse(t.slice(MARKER.length));
    } catch (e) {
      return; // bubble not fully rendered yet; revisit on next mutation
    }
    ai.dataset.cmParsed = "1";
    var wrap = ai.closest(".step.py-2") || ai;
    wrap.style.setProperty("display", "none");
    renderLibrary(payload);
  }

  function sweep(root) {
    sweepBubbles(root);
    var ais = root.querySelectorAll(".ai-message");
    for (var i = 0; i < ais.length; i++) handleMarker(ais[i]);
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
    document.addEventListener(
      "click",
      function (ev) {
        var target = ev.target;
        var b = target.closest
          ? target.closest("[data-cm-action]")
          : null;
        if (!b) return;
        var action = b.dataset.cmAction;
        var id = b.dataset.cmId;
        var row = b.closest(".cm-lib-doc");
        var currentName = row ? row.dataset.cmName || "" : "";
        var name = currentName;
        if (action === "docrename") {
          name = window.prompt("New name for this document:", currentName);
          if (name === null || !name.trim()) return;
          name = name.trim();
        }
        var shell = document.getElementById("cm-library");
        var transport = shell ? shell.dataset.transport : "composer";
        if (transport === "api") apiAction(action, id, name);
        else composerAction(action, id, name);
      },
      true
    );
  }

  if (document.body) start();
  else document.addEventListener("DOMContentLoaded", start);
})();