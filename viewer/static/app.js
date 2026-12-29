// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Spectre-Sense contributors.
// License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
(() => {
  "use strict";

  const state = {
    floorplan: null,
    live: null,
    sessions: [],
    discovery: null,     // unpaired nodes seen by the collector
    view: "2d",          // "2d" | "3d"
    mode: "view",        // "view" | "record" | "edit"
    tab: "live",         // "live" | "sessions" | "nodes"
    showLinks: true,
    showLabels: true,
    showPins: true,
    gain: 1.2,
    // Recorder form state
    emptyHouse: false,
    activity: "standing",
    duration_s: 15,
    targetPin: null,     // legacy (unused by multi-entity recorder)
    lastRecState: "idle",
    lastSavedSid: null,
    // Guided spatial target recorder
    guided: null,        // { active, targets, idx, subject, doneCount, skipCount, recording }
    // Multi-entity recorder
    roster: [],
    selSubject: "",
    staged: [],          // [{ name, species, activity, start:{floor,x_ft,y_ft,z_offset_ft}, end: {...}|null }]
    awaitingEnd: false,  // next click sets the END pin of selSubject
    editor: null,        // { sid, entities: [...], empty: bool } post-recording entity editor
    // AI tracker
    aiOn: true,
    modelStatus: null,
    // Node editing state
    draftNodes: null,
    draggingNode: null,  // { id, floor }
    nodesDirty: false,
    // 3D camera state
    cam: { yaw: -0.35, pitch: 0.48, zoom: 1.0, dragging: false, lastX: 0, lastY: 0 }
  };

  // Floor 1 remains in floorplan.json for model compatibility but is hidden in the UI.
  const SHOWN_FLOORS = [2, 3];

  // Precomputed 256-entry thermal RGBA LUT
  const LUT = new Uint8ClampedArray(256 * 4);
  (function buildLut() {
    const stops = [
      [0.00, [0, 0, 0, 0]],
      [0.10, [14, 42, 110, 65]],
      [0.28, [16, 150, 210, 145]],
      [0.50, [34, 197, 94, 185]],
      [0.72, [250, 204, 21, 215]],
      [0.88, [249, 115, 22, 235]],
      [1.00, [239, 68, 68, 250]]
    ];
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let a = stops[0], b = stops[stops.length - 1];
      for (let s = 0; s < stops.length - 1; s++) {
        if (t >= stops[s][0] && t <= stops[s + 1][0]) {
          a = stops[s]; b = stops[s + 1]; break;
        }
      }
      const span = Math.max(1e-6, b[0] - a[0]);
      const u = (t - a[0]) / span;
      LUT[i * 4 + 0] = Math.round(a[1][0] + (b[1][0] - a[1][0]) * u);
      LUT[i * 4 + 1] = Math.round(a[1][1] + (b[1][1] - a[1][1]) * u);
      LUT[i * 4 + 2] = Math.round(a[1][2] + (b[1][2] - a[1][2]) * u);
      LUT[i * 4 + 3] = Math.round(a[1][3] + (b[1][3] - a[1][3]) * u);
    }
  })();

  // Offscreen heatmap canvases (40x26) for smooth GPU bilinear upscaling
  const heatOffscreen = {};
  for (const fid of SHOWN_FLOORS) {
    const c = document.createElement("canvas");
    c.width = 40;
    c.height = 26;
    heatOffscreen[fid] = c;
  }

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isErr = false) {
    const el = $("recToast");
    el.textContent = msg;
    el.className = "toast" + (isErr ? " err" : "");
    el.classList.remove("hidden");
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  function getActiveNodes() {
    if (state.mode === "edit" && state.draftNodes) return state.draftNodes;
    const base = (state.floorplan && state.floorplan.nodes) || {};
    const live = (state.live && state.live.nodes) || {};
    const out = {};
    const ids = new Set([...Object.keys(base), ...Object.keys(live)]);
    ids.forEach(id => {
      const b = base[id] || {};
      const l = live[id] || {};
      // Retired/disabled infrastructure stays in archive data but never renders.
      if (b.link === false || b.hidden === true) return;
      // Floorplan coordinates are authoritative (updated immediately on Save Positions);
      // live telemetry only supplies online/status fields.
      out[id] = Object.assign({}, l, b, {
        online: l.online !== undefined ? l.online : b.online,
        age_s: l.age_s !== undefined ? l.age_s : b.age_s,
        rate_hz: l.rate_hz !== undefined ? l.rate_hz : b.rate_hz,
        link_count: l.link_count !== undefined ? l.link_count : b.link_count,
        ap_rssi: l.ap_rssi !== undefined ? l.ap_rssi : b.ap_rssi,
        fw: l.fw !== undefined ? l.fw : b.fw,
        ip: l.ip !== undefined ? l.ip : b.ip,
        mesh_peers: l.mesh_peers !== undefined ? l.mesh_peers : b.mesh_peers,
        ch: l.ch !== undefined ? l.ch : b.ch
      });
    });
    return out;
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || "Request failed (" + res.status + ")");
    return data;
  }

  async function loadFloorplan() {
    state.floorplan = await apiJson("/api/floorplan");
  }

  async function loadSessions() {
    const data = await apiJson("/api/sessions");
    state.sessions = data.sessions || [];
    renderSessionsList();
  }

  // ===================== Multi-entity recorder helpers =====================
  const ACTS = ["standing", "sitting", "laying_down", "walking"];
  const ADULT_Z = { standing: 3.5, walking: 3.5, sitting: 2.5, laying_down: 1.0 };
  const CHILD_Z = { standing: 2.3, walking: 2.3, sitting: 1.8, laying_down: 0.8 };
  const DOG_Z = {
    small: { standing: 1.2, walking: 1.2, sitting: 1.0, laying_down: 0.5 },
    medium: { standing: 2.0, walking: 2.0, sitting: 1.6, laying_down: 0.7 },
    large: { standing: 2.5, walking: 2.5, sitting: 2.0, laying_down: 0.8 }
  };
  const CAT_Z = { standing: 1.0, walking: 1.0, sitting: 0.8, laying_down: 0.5 };
  const DOG_SIZES = ["small", "medium", "large"];
  const EXTRA_COLORS = ["#22d3ee", "#f59e0b", "#a3e635", "#fb7185", "#818cf8", "#2dd4bf", "#f97316"];
  const CUSTOM_SUBJECTS_KEY = "csiMeshCustomSubjectsV1";
  const LEGACY_CUSTOM_PEOPLE_KEY = "csiMeshCustomPeopleV1";
  // What "＋ Add subject" can create (value of #selAddKind -> defaults).
  const SUBJECT_KINDS = {
    adult: { species: "human", age_group: "adult", base: "Adult", icon: "\u{1F9CD}", tag: "adult" },
    child: { species: "human", age_group: "child", base: "Child", icon: "\u{1F9D2}", tag: "child" },
    dog_small: { species: "dog", size: "small", base: "Small dog", icon: "\u{1F415}", tag: "small dog" },
    dog_medium: { species: "dog", size: "medium", base: "Dog", icon: "\u{1F415}", tag: "medium dog" },
    dog_large: { species: "dog", size: "large", base: "Large dog", icon: "\u{1F415}", tag: "large dog" },
    cat: { species: "cat", base: "Cat", icon: "\u{1F408}", tag: "cat" }
  };

  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, ch => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));
  }
  function ageLabel(ag) { return ag === "child" ? "child" : "adult"; }
  function normDogSize(v) {
    const s = String(v || "").trim().toLowerCase();
    if (s === "small" || s === "sm" || s === "s") return "small";
    if (s === "large" || s === "lg" || s === "l" || s === "big") return "large";
    return "medium";
  }
  function subjectIcon(species, ageGroup) {
    if (species === "dog") return "\u{1F415}";
    if (species === "cat") return "\u{1F408}";
    return ageGroup === "child" ? "\u{1F9D2}" : "\u{1F9CD}";
  }
  function zProfile(info) {
    if (info && info.species === "dog") return Object.assign({}, DOG_Z[normDogSize(info.size)]);
    if (info && info.species === "cat") return Object.assign({}, CAT_Z);
    return Object.assign({}, info && info.age_group === "child" ? CHILD_Z : ADULT_Z);
  }
  function subjectTag(info) {
    if (!info) return "";
    if (info.species === "dog") return normDogSize(info.size) + " dog";
    if (info.species === "cat") return "cat";
    return ageLabel(info.age_group);
  }
  function subjInfo(name) {
    return state.roster.find(r => r.name === name) || { name, species: "human", age_group: "adult",
      icon: "\u{1F9CD}", color: "#94a3b8", z: Object.assign({}, ADULT_Z) };
  }
  function defaultZ(name, act, ageGroup) {
    const info = subjInfo(name);
    const ag = ageGroup || info.age_group || "adult";
    if (info.species === "human" && ag === "child") {
      return CHILD_Z[act] != null ? CHILD_Z[act] : 2.3;
    }
    const z = info.z || {};
    if (z[act] != null) return z[act];
    return info.species === "dog" ? 2.0 : (info.species === "cat" ? 1.0 : 3.0);
  }
  function rosterFind(name) {
    const key = String(name || "").trim().toLowerCase();
    return state.roster.find(r => String(r.name || "").toLowerCase() === key);
  }
  function customEntry(p) {
    const name = String((p && p.name) || "").trim().slice(0, 40);
    if (!name) return null;
    const species = p.species === "dog" || p.species === "cat" ? p.species : "human";
    const age = species === "human" && p.age_group === "child" ? "child" : "adult";
    const entry = {
      name, species,
      icon: p.icon || subjectIcon(species, age),
      color: p.color || EXTRA_COLORS[state.roster.filter(r => r.custom).length % EXTRA_COLORS.length],
      custom: true
    };
    if (species === "human") entry.age_group = age;
    if (species === "dog") entry.size = normDogSize(p.size);
    entry.z = zProfile(entry);
    return entry;
  }
  function loadCustomSubjects() {
    let arr = [];
    try {
      arr = JSON.parse(localStorage.getItem(CUSTOM_SUBJECTS_KEY) || "[]");
      // pre-pets browsers only stored custom people under the old key
      if (!Array.isArray(arr) || !arr.length) {
        arr = JSON.parse(localStorage.getItem(LEGACY_CUSTOM_PEOPLE_KEY) || "[]");
      }
    } catch (err) { arr = []; }
    if (!Array.isArray(arr)) return;
    arr.forEach(p => {
      const entry = customEntry(p);
      if (!entry || rosterFind(entry.name)) return;
      state.roster.push(entry);
    });
  }
  function saveCustomSubjects() {
    try {
      const arr = state.roster.filter(r => r.custom).map(r => {
        const o = { name: r.name, species: r.species, icon: r.icon, color: r.color };
        if (r.species === "human") o.age_group = ageLabel(r.age_group);
        if (r.species === "dog") o.size = normDogSize(r.size);
        return o;
      });
      localStorage.setItem(CUSTOM_SUBJECTS_KEY, JSON.stringify(arr));
    } catch (err) { /* ignore */ }
  }
  function applyKind(info, kind) {
    info.species = kind.species;
    info.icon = kind.icon;
    if (kind.species === "human") { info.age_group = kind.age_group; delete info.size; }
    else if (kind.species === "dog") { info.size = kind.size; delete info.age_group; }
    else { delete info.age_group; delete info.size; }
    info.z = zProfile(info);
    return info;
  }
  function ensureRosterSubject(en) {
    if (!en) return;
    const species = en.species === "dog" || en.species === "cat" ? en.species : "human";
    let info = rosterFind(en.name);
    if (!info) {
      info = customEntry({ name: en.name, species: species, age_group: en.age_group, size: en.size });
      if (!info) return;
      state.roster.push(info);
      saveCustomSubjects();
      return;
    }
    if (species === "human") {
      info.age_group = en.age_group === "child" ? "child" : "adult";
      info.z = zProfile(info);
    } else if (species === "dog") {
      info.size = normDogSize(en.size || info.size);
      info.z = zProfile(info);
    }
  }
  function addSubject(kindKey, rawName) {
    const kind = SUBJECT_KINDS[kindKey] || SUBJECT_KINDS.adult;
    let name = String(rawName || "").trim().slice(0, 40);
    if (!name) {
      let i = 1;
      while (rosterFind(kind.base + " " + i)) i++;
      name = kind.base + " " + i;
    }
    let info = rosterFind(name);
    if (info) {
      // existing subject: re-apply the chosen kind (Adult 1 -> Child, Dog 1 -> large, ...)
      applyKind(info, kind);
      if (info.custom) saveCustomSubjects();
      const ent = findEnt(info.name);
      if (ent) {
        ent.species = info.species;
        if (info.species === "human") ent.age_group = info.age_group;
        if (info.species === "dog") ent.size = info.size;
        if (ent.start) ent.start.z_offset_ft = defaultZ(ent.name, ent.activity, ent.age_group);
        if (ent.end) ent.end.z_offset_ft = defaultZ(ent.name, ent.activity, ent.age_group);
      }
      selectSubject(info.name);
      showToast("Selected existing " + info.name + " (" + subjectTag(info) + ").");
    } else {
      info = { name, species: kind.species, icon: kind.icon,
        color: EXTRA_COLORS[state.roster.filter(r => r.custom).length % EXTRA_COLORS.length],
        custom: true };
      applyKind(info, kind);
      state.roster.push(info);
      saveCustomSubjects();
      selectSubject(name);
      showToast("Added " + name + " (" + subjectTag(info) + "). Tap the floor to place their pin.");
    }
    syncActiveRecordingEntities();
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
    return name;
  }
  function removeCustomSubject(name) {
    const info = rosterFind(name);
    if (!info || !info.custom) return;
    state.roster = state.roster.filter(r => r !== info);
    setActiveEntities(activeEntities().filter(e => e.name !== name));
    if (state.selSubject === name) state.selSubject = "";
    saveCustomSubjects();
    syncActiveRecordingEntities();
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
    showToast("Removed " + name + " from the roster.");
  }
  function floorBase(fid) {
    const fl = state.floorplan && state.floorplan.floors.find(f => f.id === fid);
    return fl ? fl.z_base : 0;
  }
  function activeEntities() { return state.editor ? state.editor.entities : state.staged; }
  function setActiveEntities(list) { if (state.editor) state.editor.entities = list; else state.staged = list; }
  function findEnt(name) { return activeEntities().find(e => e.name === name); }
  function actLabel(a) { return (a || "").replace("_", " "); }
  function r1(v) { return Math.round(v * 10) / 10; }

  function renderRosterChips() {
    const wrap = $("rosterChips");
    if (!wrap) return;
    wrap.innerHTML = "";
    const groups = [["human", "People"], ["dog", "Dogs"], ["cat", "Cat"]];
    groups.forEach(([sp, label]) => {
      const list = state.roster.filter(r => r.species === sp);
      if (!list.length) return;
      const lab = document.createElement("span");
      lab.className = "roster-label";
      lab.style.alignSelf = "center";
      lab.textContent = label + ":";
      wrap.appendChild(lab);
      list.forEach(r => {
        const b = document.createElement("button");
        const staged = !!findEnt(r.name);
        b.className = "subj-chip" + (state.selSubject === r.name ? " active" : "") + (staged ? " staged" : "");
        b.style.setProperty("--sc", r.color);
        const tag = sp === "human" ? ageLabel(r.age_group) : (sp === "dog" ? normDogSize(r.size) : "");
        const meta = tag ? '<span class="age-tag">' + escHtml(tag) + "</span>" : "";
        const breed = r.breed ? ' <span class="muted" style="font-size:10px">' + escHtml(r.breed) + "</span>" : "";
        b.innerHTML = "<span>" + r.icon + "</span><span>" + escHtml(r.name) + "</span>" + meta + breed +
          '<span class="dot-staged"></span>' +
          (r.custom ? '<span class="chip-rm" title="Remove ' + escHtml(r.name) + ' from the roster">\u2715</span>' : "");
        b.title = r.name + " (" + subjectTag(r) + ")" + (r.custom ? " \u00b7 click \u2715 to remove" : "");
        b.addEventListener("click", () => selectSubject(r.name));
        const rm = b.querySelector(".chip-rm");
        if (rm) rm.addEventListener("click", (ev) => { ev.stopPropagation(); removeCustomSubject(r.name); });
        wrap.appendChild(b);
      });
    });
  }

  function selectSubject(name) {
    state.selSubject = name;
    state.awaitingEnd = false;
    const e = findEnt(name);
    const act = e ? e.activity : (state.activity === "empty" ? "standing" : state.activity);
    setActivityPills(e ? e.activity : act);
    $("inpZOffset").value = e ? e.start.z_offset_ft : defaultZ(name, act);
    renderRosterChips();
    renderStagedList();
    updateTargetReadout();
    renderAll();
  }

  function setActivityPills(act) {
    state.activity = act;
    document.querySelectorAll("#activityGroup .pill").forEach(x => x.classList.toggle("active", x.dataset.val === act));
  }

  function renderStagedList() {
    const list = $("stagedList");
    if (!list) return;
    const ents = activeEntities();
    list.innerHTML = "";
    ents.forEach((e, idx) => {
      const info = subjInfo(e.name);
      const row = document.createElement("div");
      row.className = "staged-row" + (state.selSubject === e.name ? " sel" : "");
      row.style.setProperty("--sc", info.color);
      const s = e.start;
      let loc = s ? ("F" + s.floor + " (" + s.x_ft.toFixed(1) + ", " + s.y_ft.toFixed(1) + ")") : "<em>no start pin</em>";
      if (e.end) loc += " \u2192 F" + e.end.floor + " (" + e.end.x_ft.toFixed(1) + ", " + e.end.y_ft.toFixed(1) + ")";
      const ageSel = e.species === "human"
        ? '<select data-age title="Age group">' + ["adult", "child"].map(a =>
            '<option value="' + a + '"' + (ageLabel(e.age_group) === a ? " selected" : "") + ">" + a + "</option>").join("") + "</select>"
        : (e.species === "dog"
            ? '<select data-size title="Dog size">' + DOG_SIZES.map(sz =>
                '<option value="' + sz + '"' + (normDogSize(e.size) === sz ? " selected" : "") + ">" + sz + "</option>").join("") + "</select>"
            : "");
      row.innerHTML = "<span>" + info.icon + " <strong>" + escHtml(e.name) + "</strong>" + "</span>" +
        '<select data-act>' + ACTS.map(a => '<option value="' + a + '"' + (a === e.activity ? " selected" : "") + ">" + actLabel(a) + "</option>").join("") + "</select>" +
        ageSel +
        '<span class="grow muted">' + loc + (s ? " \u00b7 z+" + Number(s.z_offset_ft).toFixed(1) + " ft" : "") + "</span>" +
        '<button class="btn btn-sm btn-ghost" data-end title="Set end pin (where they moved to)">\u21e2 end</button>' +
        '<button class="btn btn-sm btn-ghost" data-rm title="Remove">\u2715</button>';
      row.addEventListener("click", (ev) => { if (ev.target.tagName !== "SELECT" && ev.target.tagName !== "BUTTON") selectSubject(e.name); });
      row.querySelector("[data-act]").addEventListener("change", (ev) => {
        e.activity = ev.target.value;
        e.start.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (e.end) e.end.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (state.selSubject === e.name) { setActivityPills(e.activity); $("inpZOffset").value = e.start.z_offset_ft; }
        syncActiveRecordingEntities();
        renderStagedList(); updateTargetReadout(); renderAll();
      });
      const ageEl = row.querySelector("[data-age]");
      if (ageEl) ageEl.addEventListener("change", (ev) => {
        e.age_group = ev.target.value === "child" ? "child" : "adult";
        const infoR = rosterFind(e.name);
        if (infoR && infoR.species === "human") {
          infoR.age_group = e.age_group;
          infoR.z = zProfile(infoR);
          if (infoR.custom) {
            infoR.icon = subjectIcon("human", e.age_group);
            saveCustomSubjects();
          }
        }
        if (e.start) e.start.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (e.end) e.end.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (state.selSubject === e.name && e.start) $("inpZOffset").value = e.start.z_offset_ft;
        syncActiveRecordingEntities();
        renderRosterChips(); renderStagedList(); renderAll();
      });
      const sizeEl = row.querySelector("[data-size]");
      if (sizeEl) sizeEl.addEventListener("change", (ev) => {
        e.size = normDogSize(ev.target.value);
        const infoR = rosterFind(e.name);
        if (infoR && infoR.species === "dog") {
          infoR.size = e.size;
          infoR.z = zProfile(infoR);
          if (infoR.custom) saveCustomSubjects();
        }
        if (e.start) e.start.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (e.end) e.end.z_offset_ft = defaultZ(e.name, e.activity, e.age_group);
        if (state.selSubject === e.name && e.start) $("inpZOffset").value = e.start.z_offset_ft;
        syncActiveRecordingEntities();
        renderRosterChips(); renderStagedList(); renderAll();
      });
      row.querySelector("[data-end]").addEventListener("click", () => {
        state.selSubject = e.name; state.awaitingEnd = true;
        if (state.mode !== "record" && !state.editor) setMode("record");
        renderRosterChips(); renderStagedList(); updateTargetReadout();
        showToast("Tap the floor where " + e.name + " ended up (any floor).");
      });
      row.querySelector("[data-rm]").addEventListener("click", () => {
        setActiveEntities(activeEntities().filter(x => x !== e));
        state.awaitingEnd = false;
        syncActiveRecordingEntities();
        renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
      });
      list.appendChild(row);
    });
  }

  function updateTargetReadout() {
    const el = $("targetReadout");
    const ents = activeEntities();
    const g = state.guided;
    if (g && g.active) {
      const t = currentGuidedTarget();
      el.className = "target-readout ready";
      el.innerHTML = t
        ? "<strong>Guided target " + (g.idx + 1) + "/" + g.targets.length + "</strong> · Floor " +
          t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ")" +
          (t.room ? " · " + t.room : "") + " · subject <strong>" + g.subject +
          "</strong> standing · press <strong>Record Current Target</strong> when you are on the pin."
        : "<strong>Guided target training complete.</strong>";
      return;
    }
    if (!state.editor && (state.emptyHouse || state.activity === "empty")) {
      el.className = "target-readout ready";
      el.innerHTML = "<strong>Empty House Baseline</strong> (<code>present = 0</code>) \u2014 make sure nobody (and no pets) are moving inside.";
      return;
    }
    const sel = state.selSubject;
    let hint;
    const e = findEnt(sel);
    if (state.awaitingEnd) hint = "Tap the floor where <strong>" + sel + "</strong> <em>ended up</em>.";
    else if (!e) hint = "Tap a floor to place <strong>" + sel + "</strong>'s start pin" + (state.activity === "walking" ? " (walking: then tap the end spot)" : "") + ".";
    else if (e.activity === "walking" && !e.end) hint = "<strong>" + sel + "</strong> is walking \u2014 tap where they ended up, or pick another subject.";
    else hint = "Tap to move <strong>" + sel + "</strong>'s start pin, or pick another subject.";
    if (state.mode !== "record" && !state.editor) hint += ' <span class="muted">(switch to <strong>Record Pin</strong> mode to place pins)</span>';
    el.className = "target-readout" + (ents.length ? " ready" : "");
    el.innerHTML = (state.editor ? "<strong>Editing saved session:</strong> " : "<strong>Staged:</strong> ") +
      (ents.length ? ents.length + " subject" + (ents.length > 1 ? "s" : "") : "none yet") + " \u00b7 " + hint;
  }


  // ===================== Guided spatial target training =====================
  function guidedBlockedBoxes(fl) {
    const out = [];
    (fl.fixtures || []).forEach(fx => {
      if (fx && Number(fx.w) > 0 && Number(fx.h) > 0)
        out.push({ x: Number(fx.x), y: Number(fx.y), w: Number(fx.w), h: Number(fx.h) });
    });
    (fl.stairs || []).forEach(st => {
      if (st && Number(st.w) > 0 && Number(st.h) > 0)
        out.push({ x: Number(st.x), y: Number(st.y), w: Number(st.w), h: Number(st.h) });
    });
    return out;
  }

  function guidedRoomLabel(fl, x, y) {
    let best = null, bestD = 9.0;
    (fl.labels || []).forEach(lb => {
      const d = Math.hypot(Number(lb.x) - x, Number(lb.y) - y);
      if (d < bestD) { best = lb; bestD = d; }
    });
    return best ? String(best.text || "") : "";
  }

  function buildGuidedTargets(spacing = 6.0) {
    if (!state.floorplan) return [];
    const dims = state.floorplan.dimensions || {};
    const floors = (state.floorplan.floors || [])
      .filter(fl => SHOWN_FLOORS.includes(Number(fl.id)))
      .sort((a, b) => Number(a.id) - Number(b.id));
    const out = [];
    floors.forEach(fl => {
      const fid = Number(fl.id);
      const w = Number(fl.width_ft || dims.width_ft || 40);
      const d = Number(fl.depth_ft || dims.depth_ft || 26);
      const nx = Math.max(2, Math.round(w / spacing));
      const ny = Math.max(2, Math.round(d / spacing));
      const xs = Array.from({ length: nx }, (_, i) => r1((i + 0.5) * w / nx));
      const ys = Array.from({ length: ny }, (_, j) => r1((j + 0.5) * d / ny));
      const boxes = guidedBlockedBoxes(fl);
      const margin = 1.0;
      ys.forEach((y, jy) => {
        const row = xs.slice();
        if (jy % 2) row.reverse();     // snake order to minimize walking
        row.forEach(x => {
          if (boxes.some(b => x > b.x - margin && x < b.x + b.w + margin &&
                              y > b.y - margin && y < b.y + b.h + margin)) return;
          out.push({ floor: fid, x: x, y: y, room: guidedRoomLabel(fl, x, y) });
        });
      });
    });
    out.forEach((t, i) => { t.index = i; });
    return out;
  }

  function currentGuidedTarget() {
    const g = state.guided;
    if (!g || !g.active || g.idx >= g.targets.length) return null;
    return g.targets[g.idx];
  }

  function renderGuidedPanel() {
    const st = $("guidedStatus");
    const btnStart = $("btnGuidedStart");
    const btnRec = $("btnGuidedRec");
    const btnSkip = $("btnGuidedSkip");
    const btnStop = $("btnGuidedStop");
    if (!st || !btnStart || !btnRec || !btnSkip || !btnStop) return;
    const g = state.guided;
    const rec = state.live && state.live.recorder;
    const recActive = !!(rec && rec.state !== "idle");
    const more = $("trainMore");
    if (more && g && g.active && !more.open) more.open = true;
    if (!g || !g.active) {
      st.textContent = "Ready · 6 ft grid on Floors 2 & 3 · " + state.duration_s + "s/target";
      btnStart.classList.remove("hidden");
      btnRec.classList.add("hidden");
      btnSkip.classList.add("hidden");
      btnStop.classList.add("hidden");
      return;
    }
    btnStart.classList.add("hidden");
    btnRec.classList.toggle("hidden", recActive);
    btnSkip.classList.toggle("hidden", recActive);
    btnStop.classList.toggle("hidden", recActive);
    btnRec.textContent = "● Record Current Target (" + state.duration_s + "s)";
    const t = currentGuidedTarget();
    if (t) {
      st.textContent = "Target " + (g.idx + 1) + "/" + g.targets.length +
        " · Floor " + t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ")" +
        (t.room ? " · " + t.room : "") + " · " + state.duration_s + "s" +
        " · " + g.doneCount + " done · " + g.skipCount + " skipped";
    } else {
      st.textContent = "Complete · " + g.doneCount + " done · " + g.skipCount + " skipped";
    }
  }

  function stageGuidedTarget() {
    const g = state.guided;
    const t = currentGuidedTarget();
    if (!g || !t) return;
    const act = "standing";
    const sinfo = subjInfo(g.subject);
    const age = sinfo.age_group === "child" ? "child" : "adult";
    const zoff = defaultZ(g.subject, act, age);
    state.selSubject = g.subject;
    state.emptyHouse = false;
    const chk = $("chkEmptyHouse");
    if (chk) chk.checked = false;
    setActivityPills(act);
    state.awaitingEnd = false;
    // Keep any extra people already staged (for multi-person/child sessions)
    // while keeping the guided target subject first as the primary label.
    const extras = (state.staged || []).filter(e => e && e.name !== g.subject).map(e => ({
      ...e,
      start: e.start ? { ...e.start } : e.start,
      end: e.end ? { ...e.end } : null
    }));
    state.staged = [{
      name: g.subject,
      species: sinfo.species,
      age_group: age,
      activity: act,
      start: { floor: t.floor, x_ft: t.x, y_ft: t.y, z_offset_ft: zoff },
      end: null
    }, ...extras];
    const zEl = $("inpZOffset");
    if (zEl) zEl.value = zoff;
    const roomEl = $("inpRoom");
    if (roomEl) roomEl.value = t.room || "";
    renderRosterChips();
    renderStagedList();
    updateTargetReadout();
    renderAll();
  }

  function finishGuidedTraining(complete) {
    const g = state.guided;
    if (!g) return;
    const done = g.doneCount, skipped = g.skipCount;
    state.guided = null;
    state.staged = [];
    state.awaitingEnd = false;
    if (state.mode === "record") setMode("view");
    renderGuidedPanel();
    renderRosterChips();
    renderStagedList();
    updateTargetReadout();
    renderAll();
    showToast((complete ? "Guided target training complete" : "Guided target training ended") +
              " — " + done + " recorded, " + skipped + " skipped.");
    loadSessions();
    loadModelStatus();
  }

  function guidedAdvance(wasSkipped) {
    const g = state.guided;
    if (!g || !g.active) return;
    if (wasSkipped) g.skipCount += 1;
    else g.doneCount += 1;
    g.idx += 1;
    if (g.idx >= g.targets.length) {
      finishGuidedTraining(true);
      return;
    }
    stageGuidedTarget();
    renderGuidedPanel();
    const t = currentGuidedTarget();
    if (t) {
      showToast((wasSkipped ? "Skipped — " : "Saved — ") +
                "next target " + (g.idx + 1) + "/" + g.targets.length +
                ": Floor " + t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ").");
    }
  }

  function renderEditZRow() {
    const row = $("editZRow");
    row.innerHTML = "";
    if (!state.draftNodes) return;
    Object.values(state.draftNodes).forEach(n => {
      const chip = document.createElement("div");
      chip.className = "edit-z-chip";
      chip.innerHTML =
        "<span>" + n.label + " (F" + n.floor + ")</span>" +
        '<label>z+<input type="number" step="0.5" min="0" max="8.5" value="' + (n.z_offset_ft ?? 3.0) + '" data-nid="' + n.id + '" />ft</label>';
      chip.querySelector("input").addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        if (!Number.isNaN(val) && state.draftNodes[n.id]) {
          state.draftNodes[n.id].z_offset_ft = Math.max(0, Math.min(8.5, val));
          const fl = state.floorplan.floors.find(f => f.id === state.draftNodes[n.id].floor);
          state.draftNodes[n.id].z = (fl ? fl.z_base : 0) + state.draftNodes[n.id].z_offset_ft;
          state.nodesDirty = true;
        }
      });
      row.appendChild(chip);
    });
  }

  function setTab(tab) {
    state.tab = tab;
    document.body.dataset.tab = tab;
    document.querySelectorAll("#tabBar [data-tab]").forEach(b => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("hidden", p.id !== "tabPanel-" + tab));
    if (tab === "live") renderAll();
  }

  function setMode(mode) {
    if (state.mode === "edit" && mode !== "edit" && state.draftNodes && state.nodesDirty) {
      if (!window.confirm("You have unsaved node position changes. Discard them?")) return;
    }
    if (state.mode === "layout" && mode !== "layout" && layout.dirty) {
      if (!window.confirm("You have unsaved layout changes. Discard them?")) return;
    }
    if (mode !== "view" && state.tab !== "live") setTab("live");
    state.mode = mode;
    document.querySelectorAll("[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
    $("editBanner").classList.toggle("hidden", mode !== "edit");
    $("recordBanner").classList.toggle("hidden", mode !== "record");
    if (mode === "edit" && state.floorplan) {
      state.draftNodes = JSON.parse(JSON.stringify(state.floorplan.nodes));
      state.nodesDirty = false;
      renderEditZRow();
    } else {
      state.nodesDirty = false;
      state.draftNodes = null;
      state.draggingNode = null;
    }
    const lp = $("layoutPanel");
    if (lp) lp.classList.toggle("hidden", mode !== "layout");
    const tc = $("trainCard");
    if (tc) tc.classList.toggle("hidden", mode === "layout");
    const inLayout = mode === "layout";
    $("view2d").classList.toggle("hidden", inLayout || state.view !== "2d");
    $("view3d").classList.toggle("hidden", inLayout || state.view !== "3d");
    if (inLayout && state.floorplan) layoutLoadFromFloorplan();
    else if (!inLayout) layout.draft = null;
    renderAll();
  }

  function setView(view) {
    state.view = view;
    document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === view));
    $("view2d").classList.toggle("hidden", view !== "2d" || state.mode === "layout");
    $("view3d").classList.toggle("hidden", view !== "3d" || state.mode === "layout");
    renderAll();
  }

  // Merge directional link reports (A<-B and B<-A) into one undirected pair per node pair.
  function liveLinkPairs() {
    const pairs = new Map();
    if (!state.live || !state.live.links) return [];
    state.live.links.forEach(lk => {
      if (!lk.fresh) return;
      const key = [lk.rx_id, lk.tx_id].sort().join("|");
      const inten = Math.min(1, (lk.norm_excess || 0) * state.gain * 0.65);
      const cur = pairs.get(key);
      if (!cur) {
        pairs.set(key, { a: lk.rx_id, b: lk.tx_id, intensity: inten, dirs: 1 });
      } else {
        cur.intensity = Math.max(cur.intensity, inten);
        cur.dirs += 1;
      }
    });
    return Array.from(pairs.values());
  }

  // Every pair of placed nodes (mesh nodes + Starlink AP), flagged live if a fresh link report exists.
  function allNodePairs(nodes) {
    const live = new Map();
    liveLinkPairs().forEach(pr => live.set([pr.a, pr.b].sort().join("|"), pr));
    const ids = Object.keys(nodes).sort();
    const out = [];
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        const key = ids[i] + "|" + ids[j];
        const lp = live.get(key);
        out.push({ a: ids[i], b: ids[j], live: !!lp, intensity: lp ? lp.intensity : 0 });
      }
    }
    // Draw idle pairs first so live/motion links render on top.
    out.sort((x, y) => (x.live - y.live) || (x.intensity - y.intensity));
    return out;
  }

  function linkColor(intensity, alphaScale) {
    if (intensity > 0.45) return "rgba(239, 68, 68, " + Math.min(1, (0.6 + intensity * 0.4) * alphaScale) + ")";
    if (intensity > 0.18) return "rgba(250, 204, 21, " + Math.min(1, (0.7 + intensity * 0.3) * alphaScale) + ")";
    return "rgba(125, 211, 252, " + (0.85 * alphaScale) + ")";
  }

  // ---- 2D Floorplan + Heatmap Canvas Renderer ----
  function drawFloor2D(floorId) {
    const canvas = $("canvasF" + floorId);
    if (!canvas || !state.floorplan) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(240, Math.round(rect.width * dpr));
    const ch = Math.max(156, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    const pad = Math.round(18 * dpr);
    const drawW = cw - pad * 2;
    const drawH = ch - pad * 2;
    const dimW = state.floorplan.dimensions.width_ft || 40;
    const dimH = state.floorplan.dimensions.depth_ft || 26;
    const toX = (ft) => pad + (ft / dimW) * drawW;
    const toY = (ft) => pad + (ft / dimH) * drawH;

    // Subtle 2-ft grid (only over this floor's footprint)
    const flDef = state.floorplan.floors.find(f => f.id === floorId) || {};
    const gridW = flDef.width_ft || dimW;
    const gridH = flDef.depth_ft || dimH;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.07)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= gridW; x += 4) {
      ctx.beginPath(); ctx.moveTo(toX(x), toY(0)); ctx.lineTo(toX(x), toY(gridH)); ctx.stroke();
    }
    for (let y = 0; y <= gridH; y += 4) {
      ctx.beginPath(); ctx.moveTo(toX(0), toY(y)); ctx.lineTo(toX(gridW), toY(y)); ctx.stroke();
    }

    const fl = state.floorplan.floors.find(f => f.id === floorId);
    if (!fl) return;
    const flW = fl.width_ft || dimW;
    const flH = fl.depth_ft || dimH;

    // 1. Heatmap layer (bilinear upscaled 40x26)
    const hm = state.live && state.live.heatmaps && state.live.heatmaps[String(floorId)];
    if (hm && hm.values) {
      const off = heatOffscreen[floorId];
      const octx = off.getContext("2d");
      const img = octx.createImageData(hm.width, hm.height);
      const vals = hm.values;
      const gain = state.gain;
      for (let i = 0; i < vals.length; i++) {
        const v = Math.min(1.0, vals[i] * (gain / 1.2));
        const lutIdx = Math.min(255, Math.max(0, Math.round(v * 255))) * 4;
        img.data[i * 4 + 0] = LUT[lutIdx + 0];
        img.data[i * 4 + 1] = LUT[lutIdx + 1];
        img.data[i * 4 + 2] = LUT[lutIdx + 2];
        img.data[i * 4 + 3] = LUT[lutIdx + 3];
      }
      octx.putImageData(img, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.beginPath();
      ctx.rect(toX(0), toY(0), toX(flW) - toX(0), toY(flH) - toY(0));
      ctx.clip();
      ctx.drawImage(off, pad, pad, drawW, drawH);
      ctx.restore();
    }


    // 2. Fixtures & Stairs
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1.2 * dpr;

    (fl.fixtures || []).forEach(fx => {
      const x = toX(fx.x), y = toY(fx.y);
      const w = (fx.w / dimW) * drawW, h = (fx.h / dimH) * drawH;
      if (fx.shape === "circle") {
        ctx.beginPath();
        ctx.arc(x + w / 2, y + h / 2, Math.min(w, h) / 2, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
      } else {
        ctx.fillRect(x, y, w, h);
        ctx.strokeRect(x, y, w, h);
      }
      if (state.showLabels && fx.label) {
        ctx.fillStyle = "rgba(203, 213, 225, 0.55)";
        ctx.font = Math.round(9 * dpr) + "px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fx.label, x + w / 2, y + h / 2);
        ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
      }
    });

    (fl.stairs || []).forEach(st => {
      const x = toX(st.x), y = toY(st.y);
      const w = (st.w / dimW) * drawW, h = (st.h / dimH) * drawH;
      ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.strokeRect(x, y, w, h);
      const n = st.treads || 8;
      for (let i = 1; i < n; i++) {
        ctx.beginPath();
        if (st.dir === "horizontal") {
          const sx = x + (w * i) / n;
          ctx.moveTo(sx, y); ctx.lineTo(sx, y + h);
        } else {
          const sy = y + (h * i) / n;
          ctx.moveTo(x, sy); ctx.lineTo(x + w, sy);
        }
        ctx.stroke();
      }
      if (state.showLabels && st.label) {
        ctx.fillStyle = "rgba(186, 230, 253, 0.7)";
        ctx.font = "600 " + Math.round(9 * dpr) + "px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(st.label, x + w / 2, y + h / 2);
      }
    });

    // 3. Walls & Doors
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 2.0 * dpr;
    ctx.lineCap = "round";
    (fl.walls || []).forEach(w => {
      ctx.beginPath();
      ctx.moveTo(toX(w[0]), toY(w[1]));
      ctx.lineTo(toX(w[2]), toY(w[3]));
      ctx.stroke();
    });

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.4 * dpr;
    (fl.doors || []).forEach(d => {
      ctx.beginPath();
      ctx.moveTo(toX(d[0]), toY(d[1]));
      ctx.lineTo(toX(d[2]), toY(d[3]));
      ctx.stroke();
    });

    // Room labels
    if (state.showLabels) {
      ctx.fillStyle = "rgba(226, 232, 240, 0.55)";
      ctx.font = "600 " + Math.round(10 * dpr) + "px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      (fl.labels || []).forEach(lb => {
        ctx.fillText(lb.text, toX(lb.x), toY(lb.y));
      });
    }

    // 4. RF links: EVERY node-to-node connection is drawn as a dotted line, all the time.
    const nodes = getActiveNodes();
    if (state.showLinks) {
      allNodePairs(nodes).forEach(pr => {
        const a = nodes[pr.a];
        const b = nodes[pr.b];
        if (!a || !b) return;
        const aHere = a.floor === floorId, bHere = b.floor === floorId;
        if (!aHere && !bHere) return;
        const sameFloor = aHere && bHere;
        const intensity = pr.intensity;
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash(sameFloor ? [5 * dpr, 4 * dpr] : [3 * dpr, 5 * dpr]);
        ctx.lineCap = "round";
        ctx.moveTo(toX(a.x), toY(a.y));
        ctx.lineTo(toX(b.x), toY(b.y));
        if (sameFloor) {
          if (pr.live) {
            ctx.lineWidth = (2.0 + intensity * 2.6) * dpr;
            ctx.strokeStyle = linkColor(intensity, 1.0);
          } else {
            ctx.lineWidth = 1.5 * dpr;
            ctx.strokeStyle = "rgba(148, 163, 184, 0.6)";
          }
        } else {
          // Cross-floor connection projected onto this floor.
          if (pr.live) {
            ctx.lineWidth = (1.3 + intensity * 1.6) * dpr;
            ctx.strokeStyle = linkColor(intensity, 0.5);
          } else {
            ctx.lineWidth = 1.0 * dpr;
            ctx.strokeStyle = "rgba(148, 163, 184, 0.3)";
          }
        }
        ctx.stroke();
        if (!sameFloor && pr.live) {
          const off = aHere ? b : a;
          const ox = toX(off.x), oy = toY(off.y);
          ctx.setLineDash([2 * dpr, 2 * dpr]);
          ctx.lineWidth = 1.2 * dpr;
          ctx.strokeStyle = "rgba(196, 181, 253, 0.7)";
          ctx.beginPath(); ctx.arc(ox, oy, 9 * dpr, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.restore();
      });
    }

    // 5. Recorded Training Pins
    if (state.showPins && state.sessions.length && state.mode !== "record" && !state.editor) {
      state.sessions.forEach((s, idx) => {
        if (s.present !== 1) return;
        const ents = (s.entities && s.entities.length) ? s.entities : [{ name: "", start: { floor: s.floor, x_ft: s.x_ft, y_ft: s.y_ft }, end: null }];
        ents.forEach(en => {
          const st = en.start || {};
          if (st.x_ft == null) return;
          const col = subjInfo(en.name).color;
          if (en.end && (en.end.floor === floorId || st.floor === floorId)) drawPathArrow2D(ctx, st, en.end, floorId, toX, toY, col, dpr, 0.55);
          if (st.floor !== floorId) return;
          const px = toX(st.x_ft), py = toY(st.y_ft);
          ctx.beginPath();
          ctx.arc(px, py, 4.5 * dpr, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.8;
          ctx.fill();
          ctx.globalAlpha = 1;
          ctx.strokeStyle = "#f3e8ff";
          ctx.lineWidth = 1.2 * dpr;
          ctx.stroke();
        });
      });
    }

    // 6a. Staged / editor entity pins (multi-entity recorder)
    if (!(state.guided && state.guided.active)) drawEntities2D(ctx, floorId, toX, toY, dpr);
    drawGuidedTargets2D(ctx, floorId, toX, toY, dpr, cw);

    // 6b. Live AI tracker overlay
    drawAiTracker2D(ctx, floorId, toX, toY, dpr, cw);

    // 6. Active Target Recording Pin (legacy)
    if (false && !state.emptyHouse && state.targetPin && state.targetPin.floor === floorId) {
      const px = toX(state.targetPin.x_ft), py = toY(state.targetPin.y_ft);
      ctx.save();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath(); ctx.arc(px, py, 9 * dpr, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(px - 13 * dpr, py); ctx.lineTo(px + 13 * dpr, py);
      ctx.moveTo(px, py - 13 * dpr); ctx.lineTo(px, py + 13 * dpr);
      ctx.stroke();
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath(); ctx.arc(px, py, 3.5 * dpr, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }

    // 7. Nodes on this floor
    Object.values(nodes).forEach(n => {
      if (n.floor !== floorId) return;
      const nx = toX(n.x), ny = toY(n.y);
      const isAp = n.kind === "ap";
      const isOn = !!n.online;
      const r = (state.mode === "edit" ? 8 : 6.5) * dpr;

      ctx.save();
      if (isAp) {
        ctx.translate(nx, ny);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = "#f59e0b";
        ctx.strokeStyle = "#fef3c7";
        ctx.lineWidth = 1.8 * dpr;
        ctx.fillRect(-r * 0.8, -r * 0.8, r * 1.6, r * 1.6);
        ctx.strokeRect(-r * 0.8, -r * 0.8, r * 1.6, r * 1.6);
      } else {
        ctx.beginPath();
        ctx.arc(nx, ny, r, 0, Math.PI * 2);
        ctx.fillStyle = isOn ? "#22c55e" : "#475569";
        ctx.fill();
        ctx.strokeStyle = state.mode === "edit" ? "#38bdf8" : (isOn ? "#dcfce7" : "#94a3b8");
        ctx.lineWidth = (state.mode === "edit" ? 2.4 : 1.6) * dpr;
        ctx.stroke();
      }
      ctx.restore();

      // Node label pill
      ctx.font = "700 " + Math.round(9.5 * dpr) + "px sans-serif";
      const txt = n.label;
      const tw = ctx.measureText(txt).width + 8 * dpr;
      const th = 14 * dpr;
      let lx = nx - tw / 2;
      let ly = ny - r - th - 3 * dpr;
      if (ly < 2) ly = ny + r + 3 * dpr;
      lx = Math.max(2, Math.min(cw - tw - 2, lx));
      ctx.fillStyle = "rgba(8, 12, 19, 0.85)";
      ctx.fillRect(lx, ly, tw, th);
      ctx.strokeStyle = isOn ? "rgba(34, 197, 94, 0.6)" : "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1;
      ctx.strokeRect(lx, ly, tw, th);
      ctx.fillStyle = "#f1f5f9";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, lx + tw / 2, ly + th / 2 + 0.5);
    });

    // Scale label
    ctx.fillStyle = "rgba(148, 163, 184, 0.5)";
    ctx.font = Math.round(9 * dpr) + "px monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(flW + " ft × " + flH + " ft", pad, ch - 3 * dpr);

    // Compass (subtle): orientation comes from floorplan.orientation
    drawCompass(ctx, cw, ch, pad, dpr);
  }


  // ===================== Entity pin drawing (2D) =====================
  function drawPathArrow2D(ctx, st, en, floorId, toX, toY, col, dpr, alpha) {
    // Dashed arrow from start to end. If the end is on another floor, draw toward the end with a floor tag.
    const a = { x: toX(st.x_ft), y: toY(st.y_ft) };
    const b = { x: toX(en.x_ft), y: toY(en.y_ft) };
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2 * dpr;
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    if (st.floor === en.floor) {
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      ctx.setLineDash([]);
      const ang = Math.atan2(b.y - a.y, b.x - a.x);
      const L = 9 * dpr;
      ctx.beginPath();
      ctx.moveTo(b.x, b.y);
      ctx.lineTo(b.x - L * Math.cos(ang - 0.45), b.y - L * Math.sin(ang - 0.45));
      ctx.lineTo(b.x - L * Math.cos(ang + 0.45), b.y - L * Math.sin(ang + 0.45));
      ctx.closePath(); ctx.fill();
    } else if (st.floor === floorId) {
      // start floor: short dashed stub + label "to F#"
      ctx.beginPath(); ctx.arc(a.x, a.y, 11 * dpr, 0, Math.PI * 2); ctx.stroke();
    } else if (en.floor === floorId) {
      ctx.beginPath(); ctx.arc(b.x, b.y, 11 * dpr, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.restore();
  }

  function drawSubjectMarker2D(ctx, x, y, info, dpr, opts) {
    const r = (opts && opts.r ? opts.r : 9) * dpr;
    ctx.save();
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = info.color; ctx.fill();
    ctx.lineWidth = 1.8 * dpr;
    ctx.strokeStyle = opts && opts.selected ? "#ffffff" : "rgba(15, 23, 42, 0.9)";
    if (opts && opts.dashed) ctx.setLineDash([3 * dpr, 2 * dpr]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = Math.round(r * 1.25) + "px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(info.icon, x, y + 0.5 * dpr);
    ctx.restore();
  }

  function drawPill(ctx, text, x, y, dpr, border, fill) {
    ctx.save();
    ctx.font = "700 " + Math.round(10 * dpr) + "px sans-serif";
    const tw = ctx.measureText(text).width + 10 * dpr;
    const th = 15 * dpr;
    ctx.fillStyle = fill || "rgba(8, 12, 19, 0.88)";
    ctx.strokeStyle = border || "rgba(148, 163, 184, 0.6)";
    ctx.lineWidth = 1.2 * dpr;
    const rx = x - tw / 2, ry = y;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(rx, ry, tw, th, 5 * dpr); else ctx.rect(rx, ry, tw, th);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(text, x, ry + th / 2 + 0.5);
    ctx.restore();
    return th;
  }

  function drawEntities2D(ctx, floorId, toX, toY, dpr) {
    if (!state.editor && state.emptyHouse) return;
    if (state.editor && state.editor.empty) return;
    const ents = activeEntities();
    ents.forEach(e => {
      if (!e.start) return;
      const info = subjInfo(e.name);
      const selected = state.selSubject === e.name;
      if (e.end) drawPathArrow2D(ctx, e.start, e.end, floorId, toX, toY, info.color, dpr, 0.95);
      if (e.start.floor === floorId) {
        const px = toX(e.start.x_ft), py = toY(e.start.y_ft);
        if (selected) {
          ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5 * dpr;
          ctx.beginPath(); ctx.arc(px, py, 13 * dpr, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
        }
        drawSubjectMarker2D(ctx, px, py, info, dpr, { selected });
        drawPill(ctx, e.name + " \u00b7 " + actLabel(e.activity) + (e.end ? " (start)" : ""), px, py + 12 * dpr, dpr, info.color);
      }
      if (e.end && e.end.floor === floorId) {
        const qx = toX(e.end.x_ft), qy = toY(e.end.y_ft);
        drawSubjectMarker2D(ctx, qx, qy, info, dpr, { dashed: true, r: 8 });
        drawPill(ctx, e.name + " end" + (e.end.floor !== e.start.floor ? " (from F" + e.start.floor + ")" : ""), qx, qy + 11 * dpr, dpr, info.color);
      } else if (e.end && e.start.floor === floorId && e.end.floor !== floorId) {
        const px = toX(e.start.x_ft), py = toY(e.start.y_ft);
        drawPill(ctx, "\u2192 ends on F" + e.end.floor, px, py + 28 * dpr, dpr, info.color);
      }
    });
  }

  function drawGuidedTargets2D(ctx, floorId, toX, toY, dpr, cw) {
    const g = state.guided;
    if (!g || !g.active) return;
    const now = performance.now();
    g.targets.forEach((t, idx) => {
      if (idx < g.idx || t.floor !== floorId) return;
      const px = toX(t.x), py = toY(t.y);
      if (idx === g.idx) {
        const pulse = 0.5 + 0.5 * Math.sin(now / 240);
        ctx.save();
        ctx.strokeStyle = "#f472b6";
        ctx.lineWidth = 2.4 * dpr;
        ctx.beginPath(); ctx.arc(px, py, (14 + 3 * pulse) * dpr, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = "rgba(244, 114, 182, 0.45)";
        ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath(); ctx.arc(px, py, (23 + 4 * pulse) * dpr, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = "#f9a8d4";
        ctx.lineWidth = 1.8 * dpr;
        ctx.beginPath();
        ctx.moveTo(px - 19 * dpr, py); ctx.lineTo(px + 19 * dpr, py);
        ctx.moveTo(px, py - 19 * dpr); ctx.lineTo(px, py + 19 * dpr);
        ctx.stroke();
        ctx.fillStyle = "#f472b6";
        ctx.beginPath(); ctx.arc(px, py, 4.5 * dpr, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
        const label = "TARGET " + (idx + 1) + "/" + g.targets.length +
          " · F" + t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ")" +
          (t.room ? " · " + t.room : "");
        const pillX = Math.max(95 * dpr, Math.min(cw - 95 * dpr, px));
        drawPill(ctx, label, pillX, py - 43 * dpr, dpr, "#f472b6");
        ctx.save();
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "600 " + Math.round(9.5 * dpr) + "px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(g.subject + " · standing", px, py + 22 * dpr);
        ctx.restore();
      } else {
        ctx.save();
        ctx.globalAlpha = 0.72;
        ctx.beginPath(); ctx.arc(px, py, 5.0 * dpr, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)"; ctx.fill();
        ctx.strokeStyle = "rgba(244, 114, 182, 0.75)";
        ctx.lineWidth = 1.3 * dpr; ctx.stroke();
        ctx.fillStyle = "#f9a8d4";
        ctx.font = "700 " + Math.round(8 * dpr) + "px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(String(idx + 1), px, py + 0.5 * dpr);
        ctx.restore();
      }
    });
  }

  // ===================== Live AI tracker drawing =====================
  function aiPrediction() {
    if (!state.aiOn || !state.live || !state.live.prediction) return null;
    const pr = state.live.prediction;
    if (!pr.model_ready) return null;
    return pr;
  }
  function speciesIcon(sp, unknown) {
    if (unknown) return "\u2753";
    return sp === "dog" ? "\U0001F415" : (sp === "cat" ? "\U0001F408" : "\U0001F9CD");
  }
  function aiColor(pr) {
    if (pr.is_unknown) return "#f97316";
    if (pr.identity) return subjInfo(pr.identity).color;
    return "#22d3ee";
  }
  function confColor(v) {
    const t = Math.max(0, Math.min(1, Number(v) || 0));
    const i = Math.round(t * 255) * 4;
    return "rgb(" + LUT[i] + "," + LUT[i + 1] + "," + LUT[i + 2] + ")";
  }
  function aiLabel(pr) {
    let who = pr.identity ? pr.identity : (pr.species ? pr.species : "Someone");
    if (!pr.identity && !pr.species) who = "Present";
    let t = who;
    if (pr.activity) t += " \u00b7 " + actLabel(pr.activity);
    if (pr.identity && pr.identity_confidence != null) {
      t += " (" + Math.round(pr.identity_confidence * 100) + "%)";
    } else if (pr.confidence != null) {
      t += " \u00b7 presence " + Math.round(pr.confidence * 100) + "%";
    }
    return t;
  }

  function drawAiTracker2D(ctx, floorId, toX, toY, dpr, cw) {
    const pr = aiPrediction();
    if (!pr) return;
    if (pr.present === false) {
      if (floorId === 1) {
        ctx.save();
        ctx.font = "700 " + Math.round(11 * dpr) + "px sans-serif";
        ctx.fillStyle = "rgba(134, 239, 172, 0.9)";
        ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText("AI: no presence detected", 22 * dpr, 22 * dpr);
        ctx.restore();
      }
      return;
    }
    if (!pr.present) return;
    const col = aiColor(pr);
    const tnow = performance.now() / 1000;
    // secondary occupancy confidence spots
    (pr.peaks || []).forEach(pk => {
      if (pk.floor !== floorId) return;
      if (pr.x != null && Math.hypot(pk.x - pr.x, pk.y - pr.y) < 3.0 && pk.floor === pr.floor) return;
      const strength = Math.max(0, Math.min(1, pk.strength != null ? pk.strength : 0.5));
      const x = toX(pk.x), y = toY(pk.y);
      const r = (5 + strength * 5) * dpr;
      ctx.save();
      ctx.globalAlpha = 0.92;
      ctx.fillStyle = confColor(strength);
      ctx.strokeStyle = "rgba(248, 250, 252, 0.9)";
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.font = "700 " + Math.round(9 * dpr) + "px monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillStyle = "rgba(248, 250, 252, 0.95)";
      ctx.fillText(Math.round(strength * 100) + "%", x, y - r - 2 * dpr);
      ctx.restore();
    });
    // breadcrumb trail
    const trail = pr.trail || [];
    trail.forEach((tp, i) => {
      if (tp.floor !== floorId) return;
      const a = (i + 1) / trail.length;
      ctx.save();
      ctx.globalAlpha = 0.08 + 0.45 * a;
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(toX(tp.x), toY(tp.y), (2 + 2.5 * a) * dpr, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    });
    if (pr.x == null || pr.floor !== floorId) return;
    const px = toX(pr.x), py = toY(pr.y);
    const conf = pr.location_confidence != null ? pr.location_confidence : (pr.confidence != null ? pr.confidence : 0.7);
    const pulse = 1 + 0.12 * Math.sin(tnow * 3.2);
    ctx.save();
    // confidence ring: lower confidence => larger uncertainty circle
    const ringR = (14 + (1 - conf) * 26) * dpr * pulse;
    ctx.beginPath(); ctx.arc(px, py, ringR, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.globalAlpha = 0.12; ctx.fill();
    ctx.globalAlpha = 0.55; ctx.strokeStyle = col; ctx.lineWidth = 1.6 * dpr; ctx.stroke();
    // glow
    const g = ctx.createRadialGradient(px, py, 2 * dpr, px, py, 22 * dpr);
    g.addColorStop(0, col); g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.globalAlpha = 0.55; ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(px, py, 22 * dpr, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    drawSubjectMarker2D(ctx, px, py, { color: col, icon: speciesIcon(pr.species, pr.is_unknown) }, dpr, { r: 10, selected: true });
    const spotTxt = pr.location_confidence != null ? " \u00b7 spot " + Math.round(pr.location_confidence * 100) + "%" : "";
    drawPill(ctx, "AI: " + aiLabel(pr) + spotTxt, px, py - 30 * dpr, dpr, col);
  }

  function drawCompass(ctx, cw, ch, pad, dpr) {
    const o = (state.floorplan && state.floorplan.orientation) || null;
    if (!o || !o.top_wall_facing) return;
    const topDeg = { N: 0, NE: 45, E: 90, SE: 135, S: 180, SW: 225, W: 270, NW: 315 }[o.top_wall_facing];
    if (topDeg == null) return;
    // Top of canvas is bearing topDeg, so north is -topDeg (clockwise) from straight up.
    const a = (-topDeg) * Math.PI / 180;
    const R = 13 * dpr;
    const cx = cw - pad - R - 2 * dpr, cy = pad + R + 2 * dpr;
    ctx.save();
    ctx.globalAlpha = 0.85;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(8, 12, 19, 0.55)"; ctx.fill();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)"; ctx.lineWidth = 1; ctx.stroke();
    const nx = Math.sin(a), ny = -Math.cos(a);
    const tipX = cx + nx * (R - 3 * dpr), tipY = cy + ny * (R - 3 * dpr);
    const tailX = cx - nx * (R - 6 * dpr), tailY = cy - ny * (R - 6 * dpr);
    ctx.strokeStyle = "rgba(248, 113, 113, 0.9)"; ctx.lineWidth = 1.6 * dpr;
    ctx.beginPath(); ctx.moveTo(tailX, tailY); ctx.lineTo(tipX, tipY); ctx.stroke();
    const hw = 3 * dpr;
    ctx.fillStyle = "rgba(248, 113, 113, 0.95)";
    ctx.beginPath();
    ctx.moveTo(tipX + nx * 2 * dpr, tipY + ny * 2 * dpr);
    ctx.lineTo(tipX - nx * 3 * dpr + ny * hw, tipY - ny * 3 * dpr - nx * hw);
    ctx.lineTo(tipX - nx * 3 * dpr - ny * hw, tipY - ny * 3 * dpr + nx * hw);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = "rgba(254, 202, 202, 0.95)";
    ctx.font = "700 " + Math.round(8 * dpr) + "px sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("N", cx - nx * (R * 0.45), cy - ny * (R * 0.45));
    ctx.fillStyle = "rgba(203, 213, 225, 0.75)";
    ctx.font = Math.round(8.5 * dpr) + "px monospace";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(o.top_wall_facing + " \u2191", cx - R - 4 * dpr, cy);
    ctx.restore();
  }

  // ---- 3D Stack View Renderer (Vanilla Canvas) ----
  function draw3DStack() {
    const canvas = $("canvas3d");
    if (!canvas || !state.floorplan) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(300, Math.round(rect.width * dpr));
    const ch = Math.max(260, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);

    const floors = (state.floorplan.floors || []).filter(fl => SHOWN_FLOORS.includes(Number(fl.id)));
    const zBases = floors.map(fl => Number(fl.z_base) || 0);
    const cz = zBases.length ? (Math.min(...zBases) + Math.max(...zBases)) / 2 : 10.5;
    const cx = 20, cy = 13;
    const cosY = Math.cos(state.cam.yaw), sinY = Math.sin(state.cam.yaw);
    const cosP = Math.cos(state.cam.pitch), sinP = Math.sin(state.cam.pitch);
    const scale = Math.min(cw, ch) * 0.0175 * state.cam.zoom;

    function proj(x, y, z) {
      const dx = x - cx;
      const dy = cy - y; // match 2D orientation: y=0 is top/back, y=depth is bottom/front
      const dz = (z - cz) * 1.15; // slight vertical stretch for clarity
      const rx = dx * cosY - dy * sinY;
      const ry = dx * sinY + dy * cosY;
      const rz = dz * cosP + ry * sinP;
      const depth = ry * cosP - dz * sinP;
      const persp = 95 / (95 + depth);
      return {
        sx: cw * 0.5 + rx * scale * persp,
        sy: ch * 0.54 - rz * scale * persp,
        depth,
        persp
      };
    }

    // Draw shown floors bottom-to-top
    floors.forEach(fl => {
      const zb = fl.z_base;
      const fw3 = fl.width_ft || state.floorplan.dimensions.width_ft || 40;
      const fd3 = fl.depth_ft || state.floorplan.dimensions.depth_ft || 26;
      const c0 = proj(0, 0, zb), c1 = proj(fw3, 0, zb), c2 = proj(fw3, fd3, zb), c3 = proj(0, fd3, zb);
      ctx.beginPath();
      ctx.moveTo(c0.sx, c0.sy); ctx.lineTo(c1.sx, c1.sy); ctx.lineTo(c2.sx, c2.sy); ctx.lineTo(c3.sx, c3.sy);
      ctx.closePath();
      ctx.fillStyle = "rgba(18, 28, 46, 0.52)";
      ctx.fill();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1.4 * dpr;
      ctx.stroke();

      // Floor label
      const lblP = proj(-2.2, 13, zb);
      ctx.fillStyle = "rgba(186, 230, 253, 0.85)";
      ctx.font = "700 " + Math.round(11 * dpr) + "px sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(fl.name, lblP.sx, lblP.sy);

      // Walls
      ctx.strokeStyle = "rgba(203, 213, 225, 0.65)";
      ctx.lineWidth = 1.3 * dpr;
      (fl.walls || []).forEach(w => {
        const a = proj(w[0], w[1], zb), b = proj(w[2], w[3], zb);
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      });

      // Volumetric heatmap hotspots on this floor (stride 2 for speed & clean glow)
      const hm = state.live && state.live.heatmaps && state.live.heatmaps[String(fl.id)];
      if (hm && hm.values) {
        const vals = hm.values;
        for (let gy = 0; gy < hm.height; gy += 1) {
          for (let gx = 0; gx < hm.width; gx += 1) {
            const raw = vals[gy * hm.width + gx];
            const v = Math.min(1.0, raw * (state.gain / 1.2));
            if (v < 0.14) continue;
            const p = proj(gx + 0.5, gy + 0.5, zb + 1.2);
            const lutIdx = Math.min(255, Math.round(v * 255)) * 4;
            const rad = (5 + v * 9) * dpr * p.persp;
            ctx.fillStyle = "rgba(" + LUT[lutIdx] + "," + LUT[lutIdx + 1] + "," + LUT[lutIdx + 2] + "," + (0.18 + v * 0.42) + ")";
            ctx.beginPath();
            ctx.arc(p.sx, p.sy, rad, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    });

    // 3D RF links: EVERY node-to-node connection across all floors, dotted, all the time
    const nodes = getActiveNodes();
    if (state.showLinks) {
      allNodePairs(nodes).forEach(pr => {
        const a = nodes[pr.a], b = nodes[pr.b];
        if (!a || !b) return;
        const pa = proj(a.x, a.y, a.z), pb = proj(b.x, b.y, b.z);
        const intensity = pr.intensity;
        ctx.save();
        ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy);
        if (pr.live) {
          ctx.lineWidth = (1.8 + intensity * 2.6) * dpr;
          ctx.strokeStyle = linkColor(intensity, 1.0);
        } else {
          ctx.lineWidth = 1.2 * dpr;
          ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        }
        ctx.stroke();
        ctx.restore();
      });
    }

    // 3D staged / editor entity pins
    if (!(!state.editor && state.emptyHouse) && !(state.editor && state.editor.empty)) {
      activeEntities().forEach(e => {
        if (!e.start) return;
        const info = subjInfo(e.name);
        const sz = floorBase(e.start.floor) + Number(e.start.z_offset_ft || 3);
        const p = proj(e.start.x_ft, e.start.y_ft, sz);
        const pb = proj(e.start.x_ft, e.start.y_ft, floorBase(e.start.floor));
        ctx.save();
        ctx.strokeStyle = info.color; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath(); ctx.moveTo(pb.sx, pb.sy); ctx.lineTo(p.sx, p.sy); ctx.stroke();
        if (e.end) {
          const q = proj(e.end.x_ft, e.end.y_ft, floorBase(e.end.floor) + Number(e.end.z_offset_ft || 3));
          ctx.globalAlpha = 0.95; ctx.setLineDash([6 * dpr, 4 * dpr]); ctx.lineWidth = 2 * dpr;
          ctx.beginPath(); ctx.moveTo(p.sx, p.sy); ctx.lineTo(q.sx, q.sy); ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath(); ctx.arc(q.sx, q.sy, 5 * dpr, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.restore();
        ctx.beginPath(); ctx.arc(p.sx, p.sy, 8 * dpr * p.persp, 0, Math.PI * 2);
        ctx.fillStyle = info.color; ctx.fill();
        ctx.strokeStyle = state.selSubject === e.name ? "#fff" : "rgba(15,23,42,0.9)"; ctx.lineWidth = 1.6 * dpr; ctx.stroke();
        ctx.font = Math.round(10 * dpr) + "px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(info.icon, p.sx, p.sy + 0.5);
        ctx.fillStyle = "#f8fafc"; ctx.font = "700 " + Math.round(10 * dpr) + "px sans-serif"; ctx.textAlign = "left";
        ctx.fillText(e.name + " \u00b7 " + actLabel(e.activity), p.sx + 10 * dpr, p.sy);
      });
    }

    // 3D live AI tracker
    drawAiTracker3D(ctx, proj, dpr, floors);

    // 3D target recording pin (legacy)
    if (false && !state.emptyHouse && state.targetPin) {
      const fl = floors.find(f => f.id === state.targetPin.floor);
      const zOff = parseFloat($("inpZOffset").value) || 3.5;
      const p = proj(state.targetPin.x_ft, state.targetPin.y_ft, (fl ? fl.z_base : 0) + zOff);
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath(); ctx.arc(p.sx, p.sy, 6 * dpr, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6 * dpr; ctx.stroke();
    }

    // 3D Nodes sorted back-to-front (with vertical drop-stem to each node's floor)
    const floorZMap = {};
    floors.forEach(fl => { floorZMap[fl.id] = fl.z_base; });
    const nodeList = Object.values(nodes).map(n => ({
      n,
      p: proj(n.x, n.y, n.z),
      pb: proj(n.x, n.y, floorZMap[n.floor] !== undefined ? floorZMap[n.floor] : n.z)
    }));
    nodeList.sort((a, b) => b.p.depth - a.p.depth);
    nodeList.forEach(({ n, p, pb }) => {
      const isAp = n.kind === "ap";
      // Vertical anchor stem + floor dot showing exact (x, y) on its floor
      ctx.save();
      ctx.strokeStyle = isAp ? "rgba(245, 158, 11, 0.55)" : (n.online ? "rgba(34, 197, 94, 0.55)" : "rgba(148, 163, 184, 0.4)");
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath(); ctx.moveTo(pb.sx, pb.sy); ctx.lineTo(p.sx, p.sy); ctx.stroke();
      ctx.beginPath(); ctx.arc(pb.sx, pb.sy, 2.5 * dpr * pb.persp, 0, Math.PI * 2);
      ctx.fillStyle = ctx.strokeStyle; ctx.fill();
      ctx.restore();
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, 6 * dpr * p.persp, 0, Math.PI * 2);
      ctx.fillStyle = isAp ? "#f59e0b" : (n.online ? "#22c55e" : "#475569");
      ctx.fill();
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.4 * dpr;
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "700 " + Math.round(10 * dpr) + "px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(n.label, p.sx + 8 * dpr, p.sy);
    });
  }

  function drawAiTracker3D(ctx, proj, dpr, floors) {
    const pr = aiPrediction();
    if (!pr || !pr.present) return;
    const col = aiColor(pr);
    const zbase = (fid) => { const f = floors.find(fl => fl.id === fid); return f ? f.z_base : 0; };
    // secondary peaks
    (pr.peaks || []).forEach(pk => {
      if (pr.x != null && pk.floor === pr.floor && Math.hypot(pk.x - pr.x, pk.y - pr.y) < 3.0) return;
      const strength = Math.max(0, Math.min(1, pk.strength != null ? pk.strength : 0.5));
      const q = proj(pk.x, pk.y, zbase(pk.floor) + 3.0);
      ctx.save(); ctx.globalAlpha = 0.9;
      ctx.fillStyle = confColor(strength); ctx.strokeStyle = "rgba(248, 250, 252, 0.9)"; ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath(); ctx.arc(q.sx, q.sy, (5 + strength * 4) * dpr * q.persp, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); ctx.restore();
    });
    // fading 3D trail
    const trail = pr.trail || [];
    if (trail.length > 1) {
      for (let i = 1; i < trail.length; i++) {
        const a = trail[i - 1], b = trail[i];
        const pa = proj(a.x, a.y, a.z), pb = proj(b.x, b.y, b.z);
        ctx.save();
        ctx.globalAlpha = 0.08 + 0.6 * (i / trail.length);
        ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
        ctx.restore();
      }
    }
    if (pr.x == null) return;
    const z = pr.z != null ? pr.z : zbase(pr.floor) + 3;
    const p = proj(pr.x, pr.y, z);
    const pb = proj(pr.x, pr.y, zbase(pr.floor));
    // vertical drop-stem to its floor plane
    ctx.save();
    ctx.strokeStyle = col; ctx.globalAlpha = 0.7; ctx.lineWidth = 1.4 * dpr;
    ctx.beginPath(); ctx.moveTo(pb.sx, pb.sy); ctx.lineTo(p.sx, p.sy); ctx.stroke();
    ctx.globalAlpha = 0.9;
    ctx.beginPath(); ctx.arc(pb.sx, pb.sy, 3 * dpr * pb.persp, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    const conf = pr.confidence != null ? pr.confidence : 0.7;
    ctx.globalAlpha = 0.45;
    ctx.beginPath(); ctx.arc(pb.sx, pb.sy, (12 + (1 - conf) * 22) * dpr * pb.persp, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
    const rr = 10 * dpr * p.persp;
    ctx.save();
    ctx.shadowColor = col; ctx.shadowBlur = 16 * dpr;
    ctx.beginPath(); ctx.arc(p.sx, p.sy, rr, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill();
    ctx.restore();
    ctx.beginPath(); ctx.arc(p.sx, p.sy, rr, 0, Math.PI * 2);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.6 * dpr; ctx.stroke();
    ctx.font = Math.round(12 * dpr) + "px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(speciesIcon(pr.species, pr.is_unknown), p.sx, p.sy + 0.5);
    drawPill(ctx, "AI: " + aiLabel(pr) + " \u00b7 F" + pr.floor, p.sx, p.sy - rr - 19 * dpr, dpr, col);
  }

  function renderAll() {
    if (!state.floorplan) return;
    if (layoutActive()) { drawLayout(); return; }
    if (state.view === "2d") {
      SHOWN_FLOORS.forEach(drawFloor2D);
    } else {
      draw3DStack();
    }
  }

  function renderLiveMeta() {
    const live = state.live;
    if (!live) return;

    const dot = $("liveDot");
    const stale = live.collector_age_s == null || live.collector_age_s > 6;
    dot.className = "brand-dot " + (stale ? "stale" : "online");
    $("collectorStatus").textContent =
      (stale ? "Collector stale" : "Live") +
      " · " + live.online_mesh_nodes + "/" + live.total_mesh_nodes + " nodes" +
      " · " + live.fresh_links + " links" +
      " · " + Number(live.packets_total || 0).toLocaleString() + " pkts";

    for (const fid of SHOWN_FLOORS) {
      const hm = live.heatmaps && live.heatmaps[String(fid)];
      const pk = hm ? hm.peak : 0;
      const el = $("peak" + fid);
      if (el) {
        el.textContent = "Peak " + pk.toFixed(2);
        el.classList.toggle("hot", pk >= 0.45);
      }
    }

    // Nodes strip
    $("nodesSummary").textContent = live.online_mesh_nodes + " / " + live.total_mesh_nodes + " online";
    const ng = $("nodesGrid");
    ng.innerHTML = "";
    Object.values(live.nodes || {}).forEach(n => {
      const card = document.createElement("div");
      card.className = "node-card" + (n.online ? "" : " offline");
      const dotCls = n.kind === "ap" ? "ap" : (n.online ? "on" : "off");
      const detail = n.kind === "ap"
        ? "AP Anchor · Floor " + n.floor
        : (n.online
            ? "F" + n.floor + " · " + n.rate_hz + " Hz · " + n.link_count + " links" + (n.ap_rssi != null ? " · AP " + n.ap_rssi + " dBm" : "")
            : "F" + n.floor + " · Offline" + (n.age_s != null ? " (" + Math.round(n.age_s) + "s ago)" : ""));
      card.innerHTML =
        '<div class="node-top"><span>' + n.label + '</span><span class="dot ' + dotCls + '"></span></div>' +
        '<div class="muted">' + detail + "</div>" +
        '<div class="muted">(' + n.x + ", " + n.y + ", z=" + n.z + " ft)</div>";
      ng.appendChild(card);
    });

    // Links table
    const fresh = (live.links || []).filter(l => l.fresh);
    $("linksSummary").textContent = fresh.length + " fresh links";
    const tb = $("linksTbody");
    tb.innerHTML = "";
    fresh.slice(0, 14).forEach(lk => {
      const pct = Math.min(100, Math.round(lk.norm_excess * state.gain * 50));
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td><strong>" + lk.rx_id + "</strong> ← " + lk.tx_id + "</td>" +
        "<td>" + lk.rssi + " dBm</td>" +
        "<td>" + lk.fps + "</td>" +
        "<td>" + lk.norm_excess.toFixed(2) + "</td>" +
        '<td><div class="bar-track"><div class="bar-fill" style="width:' + pct + '%"></div></div></td>';
      tb.appendChild(tr);
    });

    // Recorder live progress
    const rec = live.recorder;
    if (rec) {
      const active = rec.state !== "idle";
      const guidedOn = !!(state.guided && state.guided.active);
      $("btnStartRec").classList.toggle("hidden", active || guidedOn);
      $("btnStopRec").classList.toggle("hidden", !active);
      $("btnDiscardRec").classList.toggle("hidden", !active);
      $("recProgressWrap").classList.toggle("hidden", !active);

      if (rec.state === "countdown") {
        $("recStateText").textContent = "Get in position… " + rec.countdown_rem.toFixed(1) + "s";
        $("recFramesText").textContent = "0 frames";
        const pct = rec.countdown_s > 0 ? Math.min(100, ((rec.countdown_s - rec.countdown_rem) / rec.countdown_s) * 100) : 0;
        $("recProgressFill").style.width = pct + "%";
      } else if (rec.state === "recording") {
        $("recStateText").textContent = "Recording… " + rec.elapsed_s.toFixed(1) + "s / " + rec.duration_s + "s";
        $("recFramesText").textContent = rec.frames_captured + " frames";
        const pct = rec.duration_s > 0 ? Math.min(100, (rec.elapsed_s / rec.duration_s) * 100) : 0;
        $("recProgressFill").style.width = pct + "%";
      }

      if (state.lastRecState !== "idle" && rec.state === "idle") {
        const sid = rec.last_saved_session_id;
        const guidedRecording = !!(state.guided && state.guided.active && state.guided.recording);
        if (sid && sid !== state.lastSavedSid && rec.last_saved_frames > 0) {
          state.lastSavedSid = sid;
          if (guidedRecording) {
            state.guided.recording = false;
            showToast("Target saved (" + rec.last_saved_frames + " frames).");
            loadSessions().then(() => guidedAdvance(false));
          } else {
            showToast("Recording saved (" + rec.last_saved_frames + " frames). Add/adjust who was where, then Save Entities.");
            loadSessions().then(() => openEntityEditor(sid));
          }
        } else {
          if (guidedRecording) {
            state.guided.recording = false;
            showToast("Guided recording had no frames — target kept; try again.", true);
            renderAll();
          }
          loadSessions();
        }
        loadModelStatus();
      }
      state.lastRecState = rec.state;
    }
    renderGuidedPanel();
  }

  function renderSessionsList() {
    const list = $("sessionsList");
    const totalFrames = state.sessions.reduce((acc, s) => acc + (s.frame_count || 0), 0);
    $("sessionSummary").textContent = state.sessions.length + " sessions · " + totalFrames + " frames";

    if (!state.sessions.length) {
      list.innerHTML = '<div class="empty-msg">No training sessions recorded yet.</div>';
      return;
    }
    list.innerHTML = "";
    state.sessions.forEach(s => {
      const item = document.createElement("div");
      item.className = "session-item";
      let loc;
      if (s.present === 0) loc = "Empty House";
      else if (s.entities && s.entities.length) {
        loc = s.entities.map(en => {
          const st = en.start || {};
          let t = subjInfo(en.name).icon + " " + escHtml(en.name) +
            (en.species === "human" ? " (" + ageLabel(en.age_group) + ")"
              : (en.species === "dog" ? " (" + normDogSize(en.size) + " dog)" : "")) +
            " " + actLabel(en.activity) + " F" + st.floor + " (" + st.x_ft + ", " + st.y_ft + ")";
          if (en.end) t += "\u2192F" + en.end.floor + " (" + en.end.x_ft + ", " + en.end.y_ft + ")";
          return t;
        }).join(" · ");
      } else loc = "F" + s.floor + " (" + s.x_ft + ", " + s.y_ft + ", z=" + s.z_ft + " ft)";
      const extra = [s.room, s.note].filter(Boolean).join(" · ");
      item.innerHTML =
        '<div class="session-meta">' +
          '<div><span class="badge' + (s.present === 0 ? " empty" : "") + '">' + (s.present === 0 ? "empty" : ((s.entity_count || 1) + " subject" + ((s.entity_count || 1) > 1 ? "s" : ""))) + "</span> " +
          "<strong>" + loc + "</strong>" + (extra ? ' <span class="muted">· ' + extra + "</span>" : "") + "</div>" +
          '<div class="muted">' + s.frame_count + " frames · " + s.duration_s + "s · " + s.session_id + "</div>" +
        "</div>" +
        '<div class="sess-actions"><button class="btn btn-sm btn-ghost" data-edit="' + s.session_id + '">Edit Entities</button>' +
        '<button class="btn btn-sm btn-ghost" data-del="' + s.session_id + '">Delete</button></div>';
      item.querySelector("[data-edit]").addEventListener("click", () => openEntityEditor(s.session_id));
      item.querySelector("[data-del]").addEventListener("click", async () => {
        try {
          await apiJson("/api/sessions/" + encodeURIComponent(s.session_id), { method: "DELETE" });
          await loadSessions();
          renderAll();
        } catch (err) {
          showToast(err.message, true);
        }
      });
      list.appendChild(item);
    });
  }

  // ---- Canvas Pointer Interactions (Pin Placement + Node Dragging) ----
  function canvasEventToFeet(canvas, evt, floorId) {
    const rect = canvas.getBoundingClientRect();
    const pad = 18;
    const drawW = rect.width - pad * 2;
    const drawH = rect.height - pad * 2;
    const x = ((evt.clientX - rect.left - pad) / drawW) * (state.floorplan.dimensions.width_ft || 40);
    const y = ((evt.clientY - rect.top - pad) / drawH) * (state.floorplan.dimensions.depth_ft || 26);
    const flDef = (state.floorplan.floors || []).find(f => f.id === floorId) || {};
    const maxX = flDef.width_ft || state.floorplan.dimensions.width_ft || 40;
    const maxY = flDef.depth_ft || state.floorplan.dimensions.depth_ft || 26;
    return {
      x: Math.max(0, Math.min(maxX, x)),
      y: Math.max(0, Math.min(maxY, y))
    };
  }

  for (const fid of SHOWN_FLOORS) {
    const canvas = $("canvasF" + fid);
    if (!canvas) continue;
    canvas.addEventListener("pointerdown", (e) => {
      if (!state.floorplan) return;
      const pt = canvasEventToFeet(canvas, e, fid);

      if (state.mode === "edit" && state.draftNodes) {
        // Find closest node on this floor within 2.8 ft
        let best = null, bestD = 2.8;
        Object.values(state.draftNodes).forEach(n => {
          if (n.floor !== fid) return;
          const d = Math.hypot(n.x - pt.x, n.y - pt.y);
          if (d < bestD) { best = n; bestD = d; }
        });
        if (best) {
          state.draggingNode = { id: best.id, floor: fid };
          canvas.setPointerCapture(e.pointerId);
        }
        return;
      }

      if (state.mode === "record" || state.editor) {
        placeEntityPin(fid, pt);
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      if (state.mode === "edit" && state.draggingNode && state.draggingNode.floor === fid && state.draftNodes) {
        const pt = canvasEventToFeet(canvas, e, fid);
        const n = state.draftNodes[state.draggingNode.id];
        if (n) {
          n.x = Math.round(pt.x * 10) / 10;
          n.y = Math.round(pt.y * 10) / 10;
          state.nodesDirty = true;
          drawFloor2D(fid);
        }
      }
    });

    canvas.addEventListener("pointerup", () => { state.draggingNode = null; });
    canvas.addEventListener("pointercancel", () => { state.draggingNode = null; });
  }

  // ---- 3D Camera Drag & Zoom ----
  const c3d = $("canvas3d");
  c3d.addEventListener("pointerdown", (e) => {
    state.cam.dragging = true;
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
    c3d.setPointerCapture(e.pointerId);
  });
  c3d.addEventListener("pointermove", (e) => {
    if (!state.cam.dragging) return;
    const dx = e.clientX - state.cam.lastX;
    const dy = e.clientY - state.cam.lastY;
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
    state.cam.yaw += dx * 0.008;
    state.cam.pitch = Math.max(-0.2, Math.min(1.35, state.cam.pitch + dy * 0.008));
    draw3DStack();
  });
  c3d.addEventListener("pointerup", () => { state.cam.dragging = false; });
  c3d.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.cam.zoom = Math.max(0.55, Math.min(2.2, state.cam.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    draw3DStack();
  }, { passive: false });

  // ---- UI Controls Wiring ----
  document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click", () => setView(b.dataset.view)));
  document.querySelectorAll("[data-mode]").forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll("#tabBar [data-tab]").forEach(b => b.addEventListener("click", () => setTab(b.dataset.tab)));

  $("chkLinks").addEventListener("change", (e) => { state.showLinks = e.target.checked; renderAll(); });
  $("chkLabels").addEventListener("change", (e) => { state.showLabels = e.target.checked; renderAll(); });
  $("chkPins").addEventListener("change", (e) => { state.showPins = e.target.checked; renderAll(); });
  $("gainSlider").addEventListener("input", (e) => {
    state.gain = parseFloat(e.target.value);
    $("gainVal").textContent = state.gain.toFixed(1) + "×";
    renderAll();
  });

  $("btnZoomIn").addEventListener("click", () => { state.cam.zoom = Math.min(2.2, state.cam.zoom * 1.15); draw3DStack(); });
  $("btnZoomOut").addEventListener("click", () => { state.cam.zoom = Math.max(0.55, state.cam.zoom / 1.15); draw3DStack(); });
  $("btnReset3d").addEventListener("click", () => { state.cam.yaw = -0.35; state.cam.pitch = 0.48; state.cam.zoom = 1.0; draw3DStack(); });

  $("btnSaveNodes").addEventListener("click", async () => {
    if (!state.draftNodes) return;
    try {
      const res = await apiJson("/api/floorplan/nodes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nodes: state.draftNodes })
      });
      state.floorplan = res.floorplan;
      // Apply saved coordinates immediately everywhere, even before the next /api/live poll.
      if (state.live && state.live.nodes) {
        Object.keys(state.floorplan.nodes || {}).forEach(id => {
          const fn = state.floorplan.nodes[id], ln = state.live.nodes[id];
          if (fn && ln) { ln.floor = fn.floor; ln.x = fn.x; ln.y = fn.y; ln.z = fn.z; }
        });
      }
      state.nodesDirty = false;
      setMode("view");
      showToast("Saved updated node positions.");
    } catch (err) {
      showToast(err.message, true);
    }
  });
  $("btnCancelEdit").addEventListener("click", () => { state.nodesDirty = false; setMode("view"); });

  // ===================== Multi-entity pin placement =====================
  function placeEntityPin(fid, pt) {
    if (state.editor && state.editor.empty) { showToast("This session is marked Empty House. Uncheck that box to add subjects.", true); return; }
    if (!state.editor) {
      state.emptyHouse = false;
      $("chkEmptyHouse").checked = false;
    }
    let act = state.activity === "empty" ? "standing" : state.activity;
    const name = state.selSubject;
    const list = activeEntities();
    let e = list.find(x => x.name === name);
    const px = r1(pt.x), py = r1(pt.y);
    const sinfo = subjInfo(name);
    if (!e) {
      const age = sinfo.age_group === "child" ? "child" : "adult";
      e = { name, species: sinfo.species, age_group: age, activity: act,
            start: { floor: fid, x_ft: px, y_ft: py, z_offset_ft: defaultZ(name, act, age) }, end: null };
      if (sinfo.species === "dog") e.size = normDogSize(sinfo.size);
      list.push(e);
      state.awaitingEnd = false;
    } else if (state.awaitingEnd) {
      e.end = { floor: fid, x_ft: px, y_ft: py, z_offset_ft: defaultZ(name, e.activity, e.age_group) };
      state.awaitingEnd = false;
    } else if (e.activity === "walking" && !e.end) {
      e.end = { floor: fid, x_ft: px, y_ft: py, z_offset_ft: defaultZ(name, e.activity, e.age_group) };
    } else {
      e.start = { floor: fid, x_ft: px, y_ft: py, z_offset_ft: e.start ? e.start.z_offset_ft : defaultZ(name, e.activity, e.age_group) };
    }
    $("inpZOffset").value = e.start.z_offset_ft;
    syncActiveRecordingEntities();
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
  }

  function entitiesPayload(list) {
    return list.filter(e => e.start).map(e => {
      const o = { name: e.name, species: e.species, activity: e.activity,
        start: { floor: e.start.floor, x_ft: e.start.x_ft, y_ft: e.start.y_ft,
                 z_ft: Math.round((floorBase(e.start.floor) + Number(e.start.z_offset_ft)) * 100) / 100 } };
      if (e.species === "human") o.age_group = e.age_group === "child" ? "child" : "adult";
      if (e.species === "dog") o.size = normDogSize(e.size);
      if (e.end) o.end = { floor: e.end.floor, x_ft: e.end.x_ft, y_ft: e.end.y_ft,
                 z_ft: Math.round((floorBase(e.end.floor) + Number(e.end.z_offset_ft)) * 100) / 100 };
      return o;
    });
  }

  async function syncActiveRecordingEntities() {
    if (state.editor) return;
    let rec = null;
    try { rec = await apiJson("/api/record/status"); }
    catch (err) { rec = state.live && state.live.recorder; }
    if (!rec || rec.state === "idle") return;
    const ents = entitiesPayload(state.staged);
    if (!ents.length) return;
    try {
      await apiJson("/api/record/entities", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entities: ents })
      });
    } catch (err) {
      showToast("Could not update active recording entities: " + err.message, true);
    }
  }

  function entityFromServer(en) {
    const conv = (p) => p ? { floor: p.floor, x_ft: p.x_ft, y_ft: p.y_ft,
      z_offset_ft: Math.round(((p.z_ft != null ? p.z_ft : floorBase(p.floor) + 3) - floorBase(p.floor)) * 100) / 100 } : null;
    const age = en.species === "human" ? (en.age_group === "child" ? "child" : "adult") : undefined;
    return { name: en.name, species: en.species, age_group: age,
      size: en.species === "dog" ? normDogSize(en.size) : undefined,
      activity: en.activity || "standing", start: conv(en.start), end: conv(en.end) };
  }

  // ===================== Post-recording entity editor =====================
  function openEntityEditor(sid) {
    const s = state.sessions.find(x => x.session_id === sid);
    if (!s) { showToast("Session not found", true); return; }
    const editEntities = (s.entities || []).map(entityFromServer);
    editEntities.forEach(en => ensureRosterSubject(en));
    state.editor = {
      sid,
      empty: s.present === 0,
      entities: editEntities
    };
    state.awaitingEnd = false;
    $("chkEditorEmpty").checked = state.editor.empty;
    $("editorTitle").textContent = "Edit entities \u00b7 " + sid + " (" + s.frame_count + " frames, " + s.duration_s + "s)";
    $("entityEditor").classList.remove("hidden");
    if (state.view !== "2d") setView("2d");
    if (state.mode !== "record") setMode("record");
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
    $("entityEditor").scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function closeEntityEditor() {
    state.editor = null;
    state.awaitingEnd = false;
    $("entityEditor").classList.add("hidden");
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
  }

  $("btnSaveEntities").addEventListener("click", async () => {
    if (!state.editor) return;
    try {
      const body = state.editor.empty ? { entities: [], empty: true } : { entities: entitiesPayload(state.editor.entities) };
      if (!state.editor.empty && !body.entities.length) { showToast("Add at least one subject pin, or mark it Empty House.", true); return; }
      await apiJson("/api/sessions/" + encodeURIComponent(state.editor.sid) + "/entities", {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
      });
      showToast("Saved entities for " + state.editor.sid);
      closeEntityEditor();
      await loadSessions();
      loadModelStatus();
      renderAll();
    } catch (err) { showToast(err.message, true); }
  });
  $("btnCancelEntities").addEventListener("click", () => closeEntityEditor());
  $("chkEditorEmpty").addEventListener("change", (e) => {
    if (!state.editor) return;
    state.editor.empty = e.target.checked;
    renderStagedList(); updateTargetReadout(); renderAll();
  });

  $("btnSetEnd").addEventListener("click", () => {
    const e = findEnt(state.selSubject);
    if (!e) { showToast("Place " + state.selSubject + "'s start pin first.", true); return; }
    state.awaitingEnd = true;
    if (state.mode !== "record" && !state.editor) setMode("record");
    updateTargetReadout();
    showToast("Tap the floor where " + state.selSubject + " ended up (any floor).");
  });
  $("btnClearEnd").addEventListener("click", () => {
    const e = findEnt(state.selSubject);
    if (e) e.end = null;
    state.awaitingEnd = false;
    syncActiveRecordingEntities();
    renderStagedList(); updateTargetReadout(); renderAll();
  });
  $("btnClearPins").addEventListener("click", () => {
    setActiveEntities([]);
    state.awaitingEnd = false;
    renderRosterChips(); renderStagedList(); updateTargetReadout(); renderAll();
  });

  // Add subject (adult / child / small-medium-large dog / cat): saved locally and with the session.
  const addExtraBtn = $("btnAddExtraPerson");
  if (addExtraBtn) {
    addExtraBtn.addEventListener("click", () => {
      const nameEl = $("inpExtraName");
      const kindEl = $("selAddKind");
      addSubject(kindEl ? kindEl.value : "adult", nameEl ? nameEl.value : "");
      if (nameEl) { nameEl.value = ""; nameEl.focus(); }
    });
  }
  const extraNameEl = $("inpExtraName");
  if (extraNameEl) {
    extraNameEl.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        if (addExtraBtn) addExtraBtn.click();
      }
    });
  }

  document.querySelectorAll("#activityGroup .pill").forEach(p => {
    p.addEventListener("click", () => {
      const val = p.dataset.val;
      if (val === "empty") {
        if (state.editor) { showToast("Use the 'Empty House' checkbox in the editor instead.", true); return; }
        state.emptyHouse = true;
        $("chkEmptyHouse").checked = true;
        setActivityPills("empty");
        updateTargetReadout(); renderAll();
        return;
      }
      state.emptyHouse = false;
      $("chkEmptyHouse").checked = false;
      setActivityPills(val);
      const e = findEnt(state.selSubject);
      if (e) {
        e.activity = val;
        e.start.z_offset_ft = defaultZ(e.name, val, e.age_group);
        if (e.end) e.end.z_offset_ft = defaultZ(e.name, val, e.age_group);
      }
      $("inpZOffset").value = e ? e.start.z_offset_ft : defaultZ(state.selSubject, val);
      syncActiveRecordingEntities();
      renderStagedList(); updateTargetReadout(); renderAll();
    });
  });

  document.querySelectorAll("#durationGroup .pill").forEach(p => {
    p.addEventListener("click", () => {
      state.duration_s = parseInt(p.dataset.val, 10);
      document.querySelectorAll("#durationGroup .pill").forEach(x => x.classList.toggle("active", x === p));
      renderGuidedPanel();
    });
  });

  // ===================== Guided target controls =====================
  $("btnGuidedStart").addEventListener("click", () => {
    const rec = state.live && state.live.recorder;
    if (rec && rec.state !== "idle") { showToast("Stop the current recording first.", true); return; }
    if (!state.floorplan) { showToast("Floorplan not loaded yet.", true); return; }
    if (state.editor) closeEntityEditor();
    let subject = state.selSubject;
    const sinfo = subject ? subjInfo(subject) : null;
    if (!subject || !sinfo || sinfo.species !== "human") {
      const human = state.roster.find(r => r.species === "human");
      if (human) subject = human.name;
    }
    if (!subject) { showToast("Select the person who will stand on the targets first.", true); return; }
    const targets = buildGuidedTargets(6.0);
    if (!targets.length) { showToast("No target points could be generated from the floorplan.", true); return; }
    state.guided = {
      active: true, targets: targets, idx: 0, subject: subject,
      doneCount: 0, skipCount: 0, recording: false
    };
    if (state.view !== "2d") setView("2d");
    if (state.mode !== "record") setMode("record");
    stageGuidedTarget();
    renderGuidedPanel();
    renderAll();
    const t = currentGuidedTarget();
    showToast("Guided targets ready — " + targets.length + " points. Walk to target 1: Floor " +
              t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ").");
  });

  $("btnGuidedRec").addEventListener("click", async () => {
    try {
      const g = state.guided;
      if (!g || !g.active) return;
      const rec = state.live && state.live.recorder;
      if (rec && rec.state !== "idle") return;
      if (state.editor) { showToast("Finish or close the entity editor first.", true); return; }
      stageGuidedTarget();
      const t = currentGuidedTarget();
      if (!t) return;
      const ents = entitiesPayload(state.staged);
      if (!ents.length) { showToast("Could not stage the target subject.", true); return; }
      const payload = {
        present: 1,
        activity: "standing",
        room: t.room || "",
        note: "guided target " + (g.idx + 1) + "/" + g.targets.length +
              " · F" + t.floor + " (" + t.x.toFixed(1) + ", " + t.y.toFixed(1) + ")",
        duration_s: state.duration_s,
        countdown_s: 2.0,
        entities: ents
      };
      g.recording = true;
      await apiJson("/api/record/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      showToast("Recording target " + (g.idx + 1) + "/" + g.targets.length + " — hold position.");
      renderGuidedPanel();
    } catch (err) {
      if (state.guided) state.guided.recording = false;
      showToast(err.message, true);
    }
  });

  $("btnGuidedSkip").addEventListener("click", () => {
    const g = state.guided;
    if (!g || !g.active) return;
    const rec = state.live && state.live.recorder;
    if (rec && rec.state !== "idle") {
      showToast("Stop or discard the current recording before skipping.", true);
      return;
    }
    g.recording = false;
    guidedAdvance(true);
  });

  $("btnGuidedStop").addEventListener("click", () => {
    const g = state.guided;
    if (!g || !g.active) return;
    const rec = state.live && state.live.recorder;
    if (rec && rec.state !== "idle") {
      showToast("Stop or discard the current recording before ending guided training.", true);
      return;
    }
    g.recording = false;
    finishGuidedTraining(false);
  });

  $("chkEmptyHouse").addEventListener("change", (e) => {
    state.emptyHouse = e.target.checked;
    if (state.emptyHouse) setActivityPills("empty");
    else if (state.activity === "empty") setActivityPills("standing");
    updateTargetReadout();
    renderAll();
  });

  $("inpZOffset").addEventListener("input", () => {
    const v = parseFloat($("inpZOffset").value);
    const e = findEnt(state.selSubject);
    if (e && !Number.isNaN(v)) e.start.z_offset_ft = Math.max(0, Math.min(8.5, v));
    updateTargetReadout(); renderAll();
  });

  $("btnStartRec").addEventListener("click", async () => {
    try {
      if (state.editor) { showToast("Finish or close the entity editor first.", true); return; }
      const isEmpty = state.emptyHouse || state.activity === "empty";
      const payload = {
        present: isEmpty ? 0 : 1,
        activity: isEmpty ? "empty" : state.activity,
        room: $("inpRoom").value.trim(),
        note: $("inpNote").value.trim(),
        duration_s: state.duration_s,
        countdown_s: 2.0
      };
      if (!isEmpty) {
        const ents = entitiesPayload(state.staged);
        if (!ents.length) {
          showToast("Click a subject chip, switch to Record Pin mode and tap a floorplan first (or check Empty House).", true);
          return;
        }
        payload.entities = ents;
      }
      state.pendingWasEmpty = isEmpty;
      await apiJson("/api/record/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btnStopRec").addEventListener("click", async () => {
    try {
      await apiJson("/api/record/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ discard: false })
      });
    } catch (err) { showToast(err.message, true); }
  });

  $("btnDiscardRec").addEventListener("click", async () => {
    try {
      await apiJson("/api/record/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ discard: true })
      });
      showToast("Recording discarded.");
      await loadSessions();
    } catch (err) { showToast(err.message, true); }
  });


  // ===================== AI Model & Live Tracker panel =====================
  async function loadModelStatus() {
    try {
      state.modelStatus = await apiJson("/api/model/status");
      renderModelStatus();
    } catch (err) { /* ignore */ }
  }

  function fmtPct(v) { return v == null ? "\u2014" : Math.round(v * 100) + "%"; }

  function renderModelStatus() {
    const m = state.modelStatus;
    if (!m) return;
    const tr = m.training || {};
    const meta = m.meta || {};
    const met = meta.metrics || {};
    const st = $("aiStatusText");
    if (!m.ml_available) st.textContent = "ML libraries unavailable";
    else if (tr.running) st.textContent = "Training\u2026 " + (tr.progress || 0) + "%";
    else if (m.model_ready) st.textContent = "Model ready \u00b7 trained " + (meta.trained_at ? new Date(meta.trained_at).toLocaleString() : "");
    else if (m.load_error) st.textContent = String(m.load_error).replace(/^Could not load model: /, "");
    else st.textContent = "No model trained yet";

    $("btnTrainModel").disabled = !!tr.running || !m.ml_available;
    $("btnTrainModel").textContent = tr.running ? "\u23f3 Training\u2026" : "\u26a1 Train Both Models";
    $("trainProgressWrap").classList.toggle("hidden", !tr.running && tr.ok == null);
    $("trainProgressFill").style.width = (tr.progress || 0) + "%";
    $("trainStageText").textContent = tr.running ? (tr.stage || "Training\u2026") : (tr.ok ? "Training complete" : (tr.ok === false ? "Training failed" : ""));
    $("trainPctText").textContent = (tr.progress || 0) + "%";
    const logEl = $("trainLog");
    const logLines = (tr.log || []).filter(l => !l.startsWith("PROGRESS ") && !l.startsWith("RESULT "));
    logEl.classList.toggle("hidden", !logLines.length);
    logEl.textContent = logLines.slice(-14).join("\n") + (tr.error ? "\nError: " + tr.error : "");
    if (document.activeElement !== $("inpUnknownThr") && m.unknown_threshold != null) $("inpUnknownThr").value = m.unknown_threshold;

    const d = m.data || {};
    const cells = [
      ["Sessions", d.sessions != null ? d.sessions : 0],
      ["This layout", d.layout_sessions != null ? (d.layout_sessions + " / " + (d.sessions || 0)) : "\u2014"],
      ["Empty / occupied", (d.empty_sessions || 0) + " / " + (d.occupied_sessions || 0)],
      ["Presence acc.", fmtPct(met.presence_accuracy)],
      ["Floor acc.", fmtPct(met.floor_accuracy)],
      ["Position \u22648 ft", met.position_floor_aware_p8_ft != null ? fmtPct(met.position_floor_aware_p8_ft) : (met.position_mae_ft != null ? met.position_mae_ft + " ft" : "\u2014")],
      ["Activity acc.", fmtPct(met.activity_accuracy)],
      ["Identity acc.", fmtPct(met.identity_accuracy)],
      ["Inference", m.last_inference_ms != null ? m.last_inference_ms + " ms" : "\u2014"]
    ];
    $("aiMetrics").innerHTML = cells.map(c => '<div class="ai-metric"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + "</div></div>").join("");
    const allHeads = [["presence", "Presence"], ["floor", "Floor"], ["location", "Location"], ["occupancy", "Occupancy confidence"], ["activity", "Posture"], ["identity", "Who / Unknown"]];
    const active = m.active_heads || [];
    $("aiHeads").innerHTML = allHeads.map(h => '<span class="head-chip' + (active.includes(h[0]) ? "" : " off") + '">' + (active.includes(h[0]) ? "\u2713 " : "\u25cb ") + h[1] + "</span>").join("");
    $("aiTips").innerHTML = (m.tips || []).map(t => "<li>" + t + "</li>").join("");
  }

  function renderAiLive() {
    const el = $("aiLiveText");
    if (!el) return;
    const pr = state.live && state.live.prediction;
    if (!pr || !pr.model_ready) { el.innerHTML = "No model yet \u2014 record sessions, then hit <strong>Train Model</strong>."; return; }
    if (!state.aiOn) { el.textContent = "AI Tracker overlay is off."; return; }
    if (pr.present === false) { el.innerHTML = "<strong>AI:</strong> no presence detected" + (pr.confidence != null ? " (" + Math.round(pr.confidence * 100) + "%)" : ""); return; }
    if (!pr.present) { el.textContent = "AI: waiting for live frames\u2026"; return; }
    let t = "<strong>AI:</strong> " + aiLabel(pr);
    if (pr.floor != null) t += " \u00b7 Floor " + pr.floor;
    if (pr.x != null) t += " \u00b7 (" + pr.x.toFixed(1) + ", " + pr.y.toFixed(1) + ", z=" + pr.z.toFixed(1) + " ft)";
    const spots = (pr.peaks || []).length + (pr.x != null ? 1 : 0);
    if (spots >= 1) {
      t += " \u00b7 " + spots + " spot" + (spots > 1 ? "s" : "") + " \u226555%";
      if (pr.location_confidence != null) t += " (top " + Math.round(pr.location_confidence * 100) + "%)";
      if (pr.location_tol_ft != null) t += " \u00b7 \u00b1" + Math.round(pr.location_tol_ft) + " ft";
    } else {
      t += " \u00b7 heat only \u2014 no spot \u226555% confidence";
    }
    el.innerHTML = t;
  }

  $("btnTrainModel").addEventListener("click", async () => {
    try {
      await apiJson("/api/model/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      showToast("Training started\u2026");
      $("trainLog").classList.remove("hidden");
      loadModelStatus();
    } catch (err) { showToast(err.message, true); }
  });
  $("chkAiTracker").addEventListener("change", (e) => { state.aiOn = e.target.checked; renderAiLive(); renderAll(); });
  $("btnSaveThr").addEventListener("click", async () => {
    try {
      const v = parseFloat($("inpUnknownThr").value);
      await apiJson("/api/model/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ unknown_threshold: v }) });
      showToast("Unknown threshold saved: " + v);
      loadModelStatus();
    } catch (err) { showToast(err.message, true); }
  });

  // ---- Polling Loop (~5 Hz) ----
  let polling = false;
  async function pollLive() {
    if (polling) return;
    polling = true;
    try {
      state.live = await apiJson("/api/live");
      renderLiveMeta();
      renderAiLive();
      renderAll();
      renderFirmwareOta();
    } catch (err) {
      $("liveDot").className = "brand-dot stale";
      $("collectorStatus").textContent = "Disconnected from viewer API";
    } finally {
      polling = false;
    }
  }

  // =====================================================================
  // Layout editor: floors, rooms, walls, doors and node placement
  // =====================================================================
  // Storage units are feet; display converts to metres when "metric" is chosen.
  const FT_PER_M = 3.280839895013123;
  const GRID_CHOICES = { imperial: [0.5, 1, 2, 5], metric: [0.25, 0.5, 1, 2] };
  const layout = {
    draft: null, rev: null, floorId: null, tool: "select",
    units: "imperial", gridUnit: 1, snap: true,
    sel: null, drag: null, pending: null, hover: null, dirty: false,
    msgs: { errors: [], warnings: [] }
  };

  function layoutActive() { return state.mode === "layout" && !!layout.draft; }
  function luToDisp(ft) { return layout.units === "metric" ? ft / FT_PER_M : ft; }
  function luToFt(v) { return layout.units === "metric" ? v * FT_PER_M : v; }
  function luUnit() { return layout.units === "metric" ? "m" : "ft"; }
  function luR(v, d = 2) { const k = Math.pow(10, d); return Math.round(v * k) / k; }
  function luFmt(ft, digits = 2) { return luR(luToDisp(ft), digits) + " " + luUnit(); }
  function luStep() { return luToFt(layout.gridUnit); }
  function luSnap(ft) { const st = luStep(); return layout.snap && st > 0 ? Math.round(ft / st) * st : ft; }
  function luNum(str) { const v = parseFloat(String(str).replace(",", ".")); return Number.isFinite(v) ? luToFt(v) : null; }

  function layoutFloor() {
    if (!layout.draft) return null;
    return (layout.draft.floors || []).find(f => Number(f.id) === Number(layout.floorId)) || null;
  }
  function layoutFloorSize(fl) {
    const d = (layout.draft && layout.draft.dimensions) || {};
    const f = fl || layoutFloor() || {};
    return { w: Number(f.width_ft || d.width_ft || 30), d: Number(f.depth_ft || d.depth_ft || 20) };
  }
  function layoutNodesOnFloor() {
    return Object.values((layout.draft && layout.draft.nodes) || {})
      .filter(n => Number(n.floor) === Number(layout.floorId));
  }
  function layoutWalls() { const fl = layoutFloor(); return (fl && fl.walls) || []; }
  function layoutDoors() { const fl = layoutFloor(); return (fl && fl.doors) || []; }
  function layoutRooms() { const fl = layoutFloor(); return (fl && fl.rooms) || []; }
  function layoutLabels() { const fl = layoutFloor(); return (fl && fl.labels) || []; }

  const segKey = (s) => {
    const a = [luR(s[0], 3), luR(s[1], 3), luR(s[2], 3), luR(s[3], 3)];
    if (a[0] > a[2] || (a[0] === a[2] && a[1] > a[3])) return [a[2], a[3], a[0], a[1]];
    return a;
  };
  function roomSegs(r) {
    const x = r.x, y = r.y, x2 = r.x + r.w, y2 = r.y + r.h;
    return [[x, y, x2, y], [x2, y, x2, y2], [x2, y2, x, y2], [x, y2, x, y]];
  }
  function addWalls(list, segs) {
    const seen = new Set(list.map(segKey));
    segs.forEach(s => { const k = segKey(s); if (!seen.has(k)) { list.push(s.map(v => luR(v, 3))); seen.add(k); } });
  }
  function layoutMoveRoom(rm, nx, ny) {
    const fl = layoutFloor();
    const dx = nx - rm.x, dy = ny - rm.y;
    const keys = new Set(roomSegs(rm).map(segKey));
    (fl.walls || []).forEach(s => { if (keys.has(segKey(s))) { s[0] += dx; s[1] += dy; s[2] += dx; s[3] += dy; } });
    const lbl = (fl.labels || []).find(l => l.roomId === rm.id);
    if (lbl) { lbl.x += dx; lbl.y += dy; }
    rm.x = nx; rm.y = ny;
  }
  function layoutSetRoomRect(rm, nx, ny, nw, nh) {
    const fl = layoutFloor();
    const oldKeys = new Set(roomSegs(rm).map(segKey));
    fl.walls = (fl.walls || []).filter(s => !oldKeys.has(segKey(s)));
    rm.x = nx; rm.y = ny; rm.w = nw; rm.h = nh;
    addWalls(fl.walls, roomSegs(rm));
    const lbl = (fl.labels || []).find(l => l.roomId === rm.id);
    if (lbl) { lbl.x = luR(nx + nw / 2, 3); lbl.y = luR(ny + nh / 2, 3); }
  }
  function layoutRemoveRoom(rm) {
    const fl = layoutFloor();
    const keys = new Set(roomSegs(rm).map(segKey));
    fl.walls = (fl.walls || []).filter(s => !keys.has(segKey(s)));
    const cx = rm.x + rm.w / 2, cy = rm.y + rm.h / 2;
    fl.labels = (fl.labels || []).filter(l => !(l.roomId === rm.id || (Math.abs(l.x - cx) < 0.01 && Math.abs(l.y - cy) < 0.01)));
    fl.rooms = (fl.rooms || []).filter(r => r.id !== rm.id);
  }

  function lDistSeg(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const len2 = dx * dx + dy * dy;
    let t = len2 > 1e-9 ? ((px - x1) * dx + (py - y1) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }
  function layoutHitTest(pt, tol) {
    let best = null, bestD = tol;
    layoutNodesOnFloor().forEach(n => {
      const d = Math.hypot(n.x - pt.x, n.y - pt.y);
      if (d <= bestD) { best = { type: "node", id: n.id }; bestD = d; }
    });
    if (best) return best;
    const rooms = layoutRooms();
    for (let i = rooms.length - 1; i >= 0; i--) {
      const r = rooms[i];
      if (pt.x >= r.x && pt.x <= r.x + r.w && pt.y >= r.y && pt.y <= r.y + r.h) return { type: "room", id: r.id };
    }
    const segHit = (list) => {
      let hit = null, d0 = tol;
      list.forEach((s, i) => { const d = lDistSeg(pt.x, pt.y, s[0], s[1], s[2], s[3]); if (d < d0) { hit = i; d0 = d; } });
      return hit;
    };
    let i = segHit(layoutDoors());
    if (i !== null) return { type: "door", index: i };
    i = segHit(layoutWalls());
    if (i !== null) return { type: "wall", index: i };
    let lb = null, lbd = tol;
    layoutLabels().forEach((l, k) => { const d = Math.hypot(l.x - pt.x, l.y - pt.y); if (d < lbd) { lb = { type: "label", index: k }; lbd = d; } });
    return lb;
  }

  function layoutMetrics() {
    const canvas = $("layoutCanvas");
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(320, Math.round(rect.width * dpr));
    const ch = Math.max(240, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const pad = Math.round(36 * dpr);
    const { w, d } = layoutFloorSize();
    const scale = Math.min((cw - pad * 2) / w, (ch - pad * 2) / d);
    const ox = pad + ((cw - pad * 2) - w * scale) / 2;
    const oy = pad + ((ch - pad * 2) - d * scale) / 2;
    return { canvas, ctx: canvas.getContext("2d"), dpr, cw, ch, scale, ox, oy, w, d };
  }
  function layoutEventPt(ev) {
    const m = layoutMetrics();
    const rect = m.canvas.getBoundingClientRect();
    const px = (ev.clientX - rect.left) * m.dpr;
    const py = (ev.clientY - rect.top) * m.dpr;
    return { x: (px - m.ox) / m.scale, y: (py - m.oy) / m.scale };
  }
  function layoutSnapPt(pt) {
    const { w, d } = layoutFloorSize();
    return { x: Math.max(0, Math.min(w, luSnap(pt.x))), y: Math.max(0, Math.min(d, luSnap(pt.y))) };
  }

  function drawLayout() {
    if (!layout.draft) return;
    const m = layoutMetrics();
    const { ctx, dpr, cw, ch, scale, ox, oy, w, d } = m;
    const X = (v) => ox + v * scale, Y = (v) => oy + v * scale;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "rgba(15, 23, 42, 0.7)";
    ctx.fillRect(0, 0, cw, ch);

    // Grid + rulers
    const step = luStep();
    ctx.lineWidth = 1;
    ctx.font = Math.round(9 * dpr) + "px sans-serif";
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    for (let gx = 0; gx <= w + 1e-6; gx += step) {
      const major = Math.abs(Math.round(gx / step) % 5) === 0;
      ctx.strokeStyle = major ? "rgba(148,163,184,0.30)" : "rgba(148,163,184,0.10)";
      ctx.beginPath(); ctx.moveTo(X(gx), Y(0)); ctx.lineTo(X(gx), Y(d)); ctx.stroke();
      if (major) { ctx.fillStyle = "rgba(148,163,184,0.8)"; ctx.fillText(String(luR(luToDisp(gx), 1)), X(gx), oy - 13 * dpr); }
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let gy = 0; gy <= d + 1e-6; gy += step) {
      const major = Math.abs(Math.round(gy / step) % 5) === 0;
      ctx.strokeStyle = major ? "rgba(148,163,184,0.30)" : "rgba(148,163,184,0.10)";
      ctx.beginPath(); ctx.moveTo(X(0), Y(gy)); ctx.lineTo(X(w), Y(gy)); ctx.stroke();
      if (major) { ctx.fillStyle = "rgba(148,163,184,0.8)"; ctx.fillText(String(luR(luToDisp(gy), 1)), ox - 6 * dpr, Y(gy)); }
    }
    ctx.strokeStyle = "rgba(148,163,184,0.6)";
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeRect(X(0), Y(0), w * scale, d * scale);

    const fl = layoutFloor();
    if (fl) {
      // Rooms
      layoutRooms().forEach(r => {
        const sel = layout.sel && layout.sel.type === "room" && layout.sel.id === r.id;
        ctx.fillStyle = sel ? "rgba(56,189,248,0.18)" : "rgba(56,189,248,0.06)";
        ctx.fillRect(X(r.x), Y(r.y), r.w * scale, r.h * scale);
        ctx.strokeStyle = sel ? "#38bdf8" : "rgba(56,189,248,0.35)";
        ctx.setLineDash([4 * dpr, 3 * dpr]);
        ctx.lineWidth = 1.2 * dpr;
        ctx.strokeRect(X(r.x), Y(r.y), r.w * scale, r.h * scale);
        ctx.setLineDash([]);
      });
      // Stairs & fixtures (read-only)
      ctx.lineWidth = 1 * dpr;
      (fl.stairs || []).forEach(st => {
        ctx.fillStyle = "rgba(56,189,248,0.06)";
        ctx.fillRect(X(st.x), Y(st.y), st.w * scale, st.h * scale);
        ctx.strokeStyle = "rgba(148,163,184,0.4)";
        ctx.strokeRect(X(st.x), Y(st.y), st.w * scale, st.h * scale);
      });
      (fl.fixtures || []).forEach(fx => {
        ctx.strokeStyle = "rgba(148,163,184,0.35)";
        ctx.strokeRect(X(fx.x), Y(fx.y), fx.w * scale, fx.h * scale);
      });
      // Walls
      layoutWalls().forEach((s, i) => {
        const sel = layout.sel && layout.sel.type === "wall" && layout.sel.index === i;
        ctx.strokeStyle = sel ? "#f472b6" : "#cbd5e1";
        ctx.lineWidth = (sel ? 3.5 : 2.2) * dpr;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(X(s[0]), Y(s[1])); ctx.lineTo(X(s[2]), Y(s[3])); ctx.stroke();
      });
      // Doors
      layoutDoors().forEach((s, i) => {
        const sel = layout.sel && layout.sel.type === "door" && layout.sel.index === i;
        ctx.strokeStyle = sel ? "#f472b6" : "#38bdf8";
        ctx.lineWidth = (sel ? 3.5 : 3) * dpr;
        ctx.lineCap = "butt";
        ctx.beginPath(); ctx.moveTo(X(s[0]), Y(s[1])); ctx.lineTo(X(s[2]), Y(s[3])); ctx.stroke();
      });
      // Labels
      ctx.font = "600 " + Math.round(10 * dpr) + "px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      layoutLabels().forEach((l, i) => {
        const sel = layout.sel && layout.sel.type === "label" && layout.sel.index === i;
        ctx.fillStyle = sel ? "#f472b6" : "rgba(226,232,240,0.62)";
        ctx.fillText(l.text, X(l.x), Y(l.y));
      });
      // Nodes
      layoutNodesOnFloor().forEach(n => {
        const sel = layout.sel && layout.sel.type === "node" && layout.sel.id === n.id;
        const r = (sel ? 8.5 : 7) * dpr;
        ctx.beginPath();
        ctx.arc(X(n.x), Y(n.y), r, 0, Math.PI * 2);
        ctx.fillStyle = n.kind === "ap" ? "#f59e0b" : "#22c55e";
        ctx.fill();
        ctx.lineWidth = (sel ? 2.5 : 1.2) * dpr;
        ctx.strokeStyle = sel ? "#38bdf8" : "#e2e8f0";
        ctx.stroke();
        ctx.fillStyle = "rgba(226,232,240,0.9)";
        ctx.font = Math.round(10 * dpr) + "px sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(n.label || n.id, X(n.x) + r + 4 * dpr, Y(n.y));
      });
    }
    // Pending segment / room rubber band
    if (layout.pending && layout.hover) {
      const p = layout.pending, h = layout.hover;
      ctx.strokeStyle = "#fbbf24";
      ctx.setLineDash([5 * dpr, 4 * dpr]);
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      if (p.tool === "room") ctx.rect(X(Math.min(p.x, h.x)), Y(Math.min(p.y, h.y)), Math.abs(h.x - p.x) * scale, Math.abs(h.y - p.y) * scale);
      else { ctx.moveTo(X(p.x), Y(p.y)); ctx.lineTo(X(h.x), Y(h.y)); }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (layout.hover && layout.tool !== "select") {
      ctx.strokeStyle = "rgba(251,191,36,0.7)";
      ctx.lineWidth = 1 * dpr;
      const hx = X(layout.hover.x), hy = Y(layout.hover.y), t = 6 * dpr;
      ctx.beginPath(); ctx.moveTo(hx - t, hy); ctx.lineTo(hx + t, hy); ctx.moveTo(hx, hy - t); ctx.lineTo(hx, hy + t); ctx.stroke();
    }
  }

  function layoutNextId(prefix, existing) {
    let n = 1;
    const set = new Set(existing);
    while (set.has(prefix + n)) n++;
    return prefix + n;
  }
  function layoutAddFloor() {
    const fp = layout.draft;
    if (!fp) return;
    const dims = fp.dimensions || (fp.dimensions = { width_ft: 30, depth_ft: 20, floor_height_ft: 9 });
    const fh = Number(dims.floor_height_ft || 9);
    const ids = (fp.floors || []).map(f => Number(f.id));
    const id = ids.length ? Math.max.apply(null, ids) + 1 : 1;
    const zbs = (fp.floors || []).map(f => Number(f.z_base) || 0);
    const zb = zbs.length ? Math.max.apply(null, zbs) + fh : 0;
    const w = Number(dims.width_ft || 30), d = Number(dims.depth_ft || 20);
    fp.floors = fp.floors || [];
    fp.floors.push({
      id, name: "Floor " + id, subtitle: "", z_base: zb, slice_z: zb + 3.5,
      width_ft: w, depth_ft: d, rooms: [], doors: [], stairs: [], fixtures: [], labels: [],
      walls: [[0, 0, w, 0], [w, 0, w, d], [w, d, 0, d], [0, d, 0, 0]]
    });
    fp.floors.sort((a, b) => Number(a.id) - Number(b.id));
    layout.floorId = id;
    layout.sel = null; layout.pending = null; layout.dirty = true;
    buildLayoutFloorSelect(); renderLayoutPanel(); drawLayout();
  }
  function layoutDeleteFloor() {
    const fl = layoutFloor();
    if (!fl) return;
    const onFloor = Object.values(layout.draft.nodes || {}).filter(n => Number(n.floor) === Number(fl.id));
    if (onFloor.length) { showToast("Move or delete the " + onFloor.length + " node(s) on this floor first.", true); return; }
    if ((layout.draft.floors || []).length <= 1) { showToast("A floorplan needs at least one floor.", true); return; }
    if (!window.confirm("Delete " + (fl.name || ("floor " + fl.id)) + " and everything on it?")) return;
    layout.draft.floors = layout.draft.floors.filter(f => Number(f.id) !== Number(fl.id));
    layout.floorId = layout.draft.floors[0].id;
    layout.sel = null; layout.pending = null; layout.dirty = true;
    buildLayoutFloorSelect(); renderLayoutPanel(); drawLayout();
  }
  function layoutAddNodeAt(pt) {
    const fl = layoutFloor();
    if (!fl) return null;
    const id = layoutNextId("node-", Object.keys(layout.draft.nodes || {}));
    const { w, d } = layoutFloorSize(fl);
    const x = Math.max(0, Math.min(w, luR(luSnap(pt ? pt.x : w / 2), 3)));
    const y = Math.max(0, Math.min(d, luR(luSnap(pt ? pt.y : d / 2), 3)));
    layout.draft.nodes[id] = {
      id, label: id, mac: "", kind: "mesh", floor: Number(fl.id), x, y,
      z: luR(Number(fl.z_base || 0) + 3, 2), z_offset_ft: 3, link: true, heatmap_floors: [], notes: ""
    };
    layout.sel = { type: "node", id };
    layout.dirty = true;
    return id;
  }
  function layoutAddRoom(x, y, w, h) {
    const fl = layoutFloor();
    if (!fl) return;
    fl.rooms = fl.rooms || []; fl.walls = fl.walls || []; fl.labels = fl.labels || [];
    const id = layoutNextId("room-", fl.rooms.map(r => r.id));
    const names = new Set(fl.rooms.map(r => r.name));
    let i = 1, name = "Room " + i;
    while (names.has(name)) { i++; name = "Room " + i; }
    const room = { id, name, x: luR(x, 3), y: luR(y, 3), w: luR(w, 3), h: luR(h, 3) };
    fl.rooms.push(room);
    addWalls(fl.walls, roomSegs(room));
    fl.labels.push({ x: luR(x + w / 2, 3), y: luR(y + h / 2, 3), text: name, roomId: id });
    layout.sel = { type: "room", id };
    layout.dirty = true;
  }
  function layoutDeleteSelected() {
    const sel = layout.sel, fl = layoutFloor();
    if (!sel || !fl) return;
    if (sel.type === "node") delete layout.draft.nodes[sel.id];
    else if (sel.type === "room") {
      const rm = (fl.rooms || []).find(r => r.id === sel.id);
      if (rm) layoutRemoveRoom(rm);
    } else if (sel.type === "wall") fl.walls.splice(sel.index, 1);
    else if (sel.type === "door") fl.doors.splice(sel.index, 1);
    else if (sel.type === "label") fl.labels.splice(sel.index, 1);
    layout.sel = null; layout.dirty = true;
    renderLayoutPanel(); drawLayout();
  }

  function onLayoutPointerDown(ev) {
    if (!layoutActive()) return;
    const cv = $("layoutCanvas");
    const raw = layoutEventPt(ev);
    const pt = layoutSnapPt(raw);
    const tol = 10 / layoutMetrics().scale;
    if (layout.tool === "select") {
      const hit = layoutHitTest(raw, tol);
      layout.sel = hit || null;
      if (hit && hit.type === "node") { layout.drag = { type: "node", id: hit.id }; cv.setPointerCapture(ev.pointerId); }
      else if (hit && hit.type === "room") {
        const rm = layoutRooms().find(r => r.id === hit.id);
        if (rm) { layout.drag = { type: "room", id: hit.id, ox: raw.x - rm.x, oy: raw.y - rm.y }; cv.setPointerCapture(ev.pointerId); }
      }
      renderLayoutPanel(); drawLayout();
      return;
    }
    if (layout.tool === "node") {
      const hit = layoutHitTest(raw, tol);
      if (hit && hit.type === "node") { layout.sel = hit; layout.drag = { type: "node", id: hit.id }; }
      else { const id = layoutAddNodeAt(pt); if (id) layout.drag = { type: "node", id }; }
      cv.setPointerCapture(ev.pointerId);
      renderLayoutPanel(); drawLayout();
      return;
    }
    if (layout.tool === "room") {
      layout.pending = { tool: "room", x: pt.x, y: pt.y };
      layout.hover = pt;
      cv.setPointerCapture(ev.pointerId);
      drawLayout();
      return;
    }
    if (layout.tool === "wall" || layout.tool === "door") {
      if (!layout.pending) {
        layout.pending = { tool: layout.tool, x: pt.x, y: pt.y };
        layout.hover = pt;
        drawLayout();
        return;
      }
      const a = layout.pending;
      const fl = layoutFloor();
      layout.pending = null;
      if (fl && Math.hypot(pt.x - a.x, pt.y - a.y) >= 0.1) {
        const seg = [luR(a.x, 3), luR(a.y, 3), luR(pt.x, 3), luR(pt.y, 3)];
        const list = layout.tool === "wall" ? (fl.walls = fl.walls || []) : (fl.doors = fl.doors || []);
        addWalls(list, [seg]);
        layout.sel = { type: layout.tool, index: list.findIndex(s => segKey(s).join() === segKey(seg).join()) };
        layout.dirty = true;
      }
      renderLayoutPanel(); drawLayout();
    }
  }
  function onLayoutPointerMove(ev) {
    if (!layoutActive()) return;
    const raw = layoutEventPt(ev);
    const pt = layoutSnapPt(raw);
    layout.hover = pt;
    if (layout.drag) {
      if (layout.drag.type === "node") {
        const n = layout.draft.nodes[layout.drag.id];
        if (n) { n.x = luR(pt.x, 3); n.y = luR(pt.y, 3); layout.dirty = true; }
        drawLayout();
        renderLayoutItemProps();
        return;
      }
      if (layout.drag.type === "room") {
        const rm = layoutRooms().find(r => r.id === layout.drag.id);
        if (rm) {
          const { w, d } = layoutFloorSize();
          const nx = Math.max(0, Math.min(w - rm.w, luSnap(raw.x - layout.drag.ox)));
          const ny = Math.max(0, Math.min(d - rm.h, luSnap(raw.y - layout.drag.oy)));
          layoutMoveRoom(rm, luR(nx, 3), luR(ny, 3));
          layout.dirty = true;
          drawLayout();
          renderLayoutItemProps();
          return;
        }
      }
    }
    if (layout.pending) drawLayout();
  }
  function onLayoutPointerUp(ev) {
    if (!layoutActive()) return;
    if (layout.pending && layout.pending.tool === "room") {
      const pt = layoutSnapPt(layoutEventPt(ev));
      const a = layout.pending;
      layout.pending = null;
      const x = Math.min(a.x, pt.x), y = Math.min(a.y, pt.y);
      const w = Math.abs(pt.x - a.x), h = Math.abs(pt.y - a.y);
      if (w >= 1 && h >= 1) { layoutAddRoom(x, y, w, h); renderLayoutPanel(); }
      drawLayout();
      return;
    }
    layout.drag = null;
  }

  function buildLayoutFloorSelect() {
    const sel = $("layoutFloor");
    if (!sel) return;
    const floors = (layout.draft && layout.draft.floors) || [];
    sel.innerHTML = floors.map(f => `<option value="${f.id}">${escHtml(f.name || ("Floor " + f.id))}</option>`).join("");
    if (layout.floorId != null) sel.value = String(layout.floorId);
  }
  function layoutField(label, id, value, opts) {
    opts = opts || {};
    const type = opts.type || "text";
    const step = opts.step ? ` step="${opts.step}"` : "";
    const ph = opts.placeholder ? ` placeholder="${escHtml(opts.placeholder)}"` : "";
    return `<div class="layout-field"><label for="${id}">${escHtml(label)}</label>` +
      `<input id="${id}" type="${type}"${step}${ph} value="${escHtml(String(value))}" /></div>`;
  }
  function onLayoutInput(id, fn) {
    const el = $(id);
    if (!el) return;
    el.addEventListener("change", () => { fn(el.value, el); layout.dirty = true; renderLayoutMsgs(); });
  }
  function syncHouseDims() {
    const fp = layout.draft;
    const floors = fp.floors || [];
    fp.dimensions = fp.dimensions || {};
    fp.dimensions.width_ft = Math.max.apply(null, floors.map(f => Number(f.width_ft) || 0).concat([1]));
    fp.dimensions.depth_ft = Math.max.apply(null, floors.map(f => Number(f.depth_ft) || 0).concat([1]));
  }
  function applyFloorZ(fl) {
    const zb = Number(fl.z_base) || 0;
    Object.values(layout.draft.nodes || {}).forEach(n => {
      if (Number(n.floor) === Number(fl.id)) n.z = luR(zb + (Number(n.z_offset_ft) || 0), 2);
    });
  }
  function relayoutFloorHeights() {
    const fp = layout.draft;
    const h = Number((fp.dimensions || {}).floor_height_ft || 9);
    (fp.floors || []).forEach(fl => {
      fl.z_base = luR((Number(fl.id) - 1) * h, 3);
      fl.slice_z = luR(fl.z_base + 3.5, 3);
      applyFloorZ(fl);
    });
  }

  function renderLayoutFloorProps() {
    const host = $("layoutFloorProps");
    const fl = layoutFloor();
    if (!fl) { host.innerHTML = "<h4>Floor</h4><div class=\"muted\">No floor selected.</div>"; return; }
    const d = layout.draft.dimensions || {};
    const u = luUnit();
    host.innerHTML = `<h4>Floor ${escHtml(String(fl.id))}</h4>` +
      layoutField("Name", "lpFloorName", fl.name || "") +
      layoutField("Subtitle", "lpFloorSubtitle", fl.subtitle || "") +
      layoutField(`Width (${u})`, "lpFloorW", luR(luToDisp(fl.width_ft || d.width_ft || 30), 3), { type: "number", step: "any" }) +
      layoutField(`Depth (${u})`, "lpFloorD", luR(luToDisp(fl.depth_ft || d.depth_ft || 20), 3), { type: "number", step: "any" }) +
      layoutField(`Storey height (${u})`, "lpFloorH", luR(luToDisp(d.floor_height_ft || 9), 3), { type: "number", step: "any" }) +
      layoutField(`z base (${u})`, "lpFloorZ", luR(luToDisp(fl.z_base || 0), 3), { type: "number", step: "any" });
    onLayoutInput("lpFloorName", (v) => { fl.name = v.slice(0, 40); buildLayoutFloorSelect(); renderLayoutMsgs(); });
    onLayoutInput("lpFloorSubtitle", (v) => { fl.subtitle = v.slice(0, 60); });
    onLayoutInput("lpFloorW", (v) => { const n = luNum(v); if (n && n > 0) { fl.width_ft = luR(n, 3); syncHouseDims(); } drawLayout(); });
    onLayoutInput("lpFloorD", (v) => { const n = luNum(v); if (n && n > 0) { fl.depth_ft = luR(n, 3); syncHouseDims(); } drawLayout(); });
    onLayoutInput("lpFloorH", (v) => { const n = luNum(v); if (n && n > 0) { layout.draft.dimensions.floor_height_ft = luR(n, 3); relayoutFloorHeights(); renderLayoutPanel(); } drawLayout(); });
    onLayoutInput("lpFloorZ", (v) => { const n = luNum(v); if (n !== null && n >= 0) { fl.z_base = luR(n, 3); fl.slice_z = luR(n + 3.5, 3); applyFloorZ(fl); renderLayoutPanel(); } drawLayout(); });
  }

  function layoutLocalChecks() {
    const out = [];
    const fp = layout.draft;
    if (!fp) return out;
    const floors = fp.floors || [];
    if (!floors.length) out.push("Add at least one floor.");
    const nodes = Object.values(fp.nodes || {});
    floors.forEach(fl => {
      const any = nodes.filter(n => Number(n.floor) === Number(fl.id)).length;
      const mesh = nodes.filter(n => Number(n.floor) === Number(fl.id) && (n.kind || "mesh") === "mesh").length;
      if (any && mesh < 3) out.push("Floor " + fl.id + ": " + mesh + " mesh node(s) - localisation needs about 3 per floor.");
    });
    nodes.filter(n => !String(n.mac || "").trim()).forEach(n => out.push("Node " + n.id + " has no MAC - live telemetry cannot map to it yet."));
    if (layout.dirty) out.push("Unsaved changes - click Save layout to apply.");
    return out;
  }
  function renderLayoutMsgs() {
    const host = $("layoutMsgs");
    if (!host) return;
    const rows = [];
    (layout.msgs.errors || []).forEach(t => rows.push(["err", t]));
    (layout.msgs.warnings || []).forEach(t => rows.push(["warn", t]));
    layoutLocalChecks().forEach(t => rows.push(["warn", t]));
    host.innerHTML = "<h4>Checks</h4>" + (rows.length
      ? "<ul>" + rows.map(r => `<li class="${r[0]}">${escHtml(r[1])}</li>`).join("") + "</ul>"
      : "<div class=\"muted\">No issues.</div>");
  }

  function renderLayoutItemProps() {
    const host = $("layoutItemProps");
    if (!host) return;
    const sel = layout.sel;
    const u = luUnit();
    if (!sel) {
      host.innerHTML = "<h4>Selection</h4><div class=\"muted\">Click a node, room, wall, door or label - or pick a tool above. Drag nodes/rooms to move them.</div>";
      return;
    }
    const fl = layoutFloor();
    if (sel.type === "node") {
      const n = (layout.draft.nodes || {})[sel.id];
      if (!n) { layout.sel = null; host.innerHTML = ""; return; }
      const floors = layout.draft.floors || [];
      host.innerHTML = `<h4>Node ${escHtml(n.id)}</h4>` +
        layoutField("Label", "lpNodeLabel", n.label || "") +
        layoutField("MAC", "lpNodeMac", n.mac || "", { placeholder: "aa:bb:cc:dd:ee:ff" }) +
        `<div class="layout-field"><label for="lpNodeKind">Kind</label><select id="lpNodeKind">` +
        `<option value="mesh"${n.kind !== "ap" ? " selected" : ""}>mesh node</option>` +
        `<option value="ap"${n.kind === "ap" ? " selected" : ""}>AP / transmitter</option></select></div>` +
        `<div class="layout-field"><label for="lpNodeFloor">Floor</label><select id="lpNodeFloor">` +
        floors.map(f => `<option value="${f.id}"${Number(f.id) === Number(n.floor) ? " selected" : ""}>${escHtml(f.name || ("Floor " + f.id))}</option>`).join("") +
        `</select></div>` +
        layoutField(`X (${u})`, "lpNodeX", luR(luToDisp(n.x), 3), { type: "number", step: "any" }) +
        layoutField(`Y (${u})`, "lpNodeY", luR(luToDisp(n.y), 3), { type: "number", step: "any" }) +
        layoutField(`Height above floor (${u})`, "lpNodeZ", luR(luToDisp(n.z_offset_ft || 0), 3), { type: "number", step: "any" }) +
        layoutField(`Z above ground (${u})`, "lpNodeZabs", luR(luToDisp(n.z || 0), 3), { type: "number", step: "any" }) +
        layoutField("Heatmap floors", "lpNodeHF", (n.heatmap_floors || []).join(","), { placeholder: "e.g. 2,3" }) +
        `<label class="chk"><input type="checkbox" id="lpNodeLink"${n.link === false ? "" : " checked"} /> Use as transmitter</label>`;
      const clampXY = () => {
        const { w, d } = layoutFloorSize((layout.draft.floors || []).find(f => Number(f.id) === Number(n.floor)) || fl);
        n.x = Math.max(0, Math.min(w, Number(n.x) || 0));
        n.y = Math.max(0, Math.min(d, Number(n.y) || 0));
      };
      onLayoutInput("lpNodeLabel", (v) => { n.label = v.slice(0, 40); drawLayout(); });
      onLayoutInput("lpNodeMac", (v) => { n.mac = v.trim().toLowerCase(); renderLayoutMsgs(); });
      onLayoutInput("lpNodeHF", (v) => { n.heatmap_floors = v.split(/[ ,;]+/).map(s => parseInt(s, 10)).filter(v2 => Number.isFinite(v2)); });
      $("lpNodeKind").addEventListener("change", (e) => { n.kind = e.target.value; layout.dirty = true; drawLayout(); renderLayoutMsgs(); });
      $("lpNodeFloor").addEventListener("change", (e) => {
        const nf = Number(e.target.value);
        n.floor = nf;
        const tgt = (layout.draft.floors || []).find(f => Number(f.id) === nf);
        if (tgt) { n.z = luR(Number(tgt.z_base || 0) + (Number(n.z_offset_ft) || 0), 2); }
        clampXY(); layout.floorId = nf; layout.dirty = true;
        buildLayoutFloorSelect(); renderLayoutPanel(); drawLayout();
      });
      onLayoutInput("lpNodeX", (v) => { const x = luNum(v); if (x !== null) n.x = x; clampXY(); layout.sel = { type: "node", id: n.id }; drawLayout(); renderLayoutItemProps(); });
      onLayoutInput("lpNodeY", (v) => { const y = luNum(v); if (y !== null) n.y = y; clampXY(); drawLayout(); renderLayoutItemProps(); });
      onLayoutInput("lpNodeZ", (v) => {
        const z = luNum(v); if (z === null) return;
        n.z_offset_ft = luR(Math.max(0, z), 3);
        n.z = luR(Number((fl || {}).z_base || 0) + n.z_offset_ft, 2);
        drawLayout(); renderLayoutItemProps();
      });
      onLayoutInput("lpNodeZabs", (v) => {
        const z = luNum(v); if (z === null) return;
        n.z = luR(z, 2);
        n.z_offset_ft = luR(Math.max(0, z - Number((fl || {}).z_base || 0)), 3);
        drawLayout(); renderLayoutItemProps();
      });
      $("lpNodeLink").addEventListener("change", (e) => { n.link = e.target.checked; layout.dirty = true; });
      return;
    }
    if (sel.type === "room") {
      const rm = (layoutRooms() || []).find(r => r.id === sel.id);
      if (!rm) { layout.sel = null; host.innerHTML = ""; return; }
      host.innerHTML = `<h4>Room ${escHtml(rm.id)}</h4>` +
        layoutField("Name", "lpRoomName", rm.name || "") +
        layoutField(`X (${u})`, "lpRoomX", luR(luToDisp(rm.x), 3), { type: "number", step: "any" }) +
        layoutField(`Y (${u})`, "lpRoomY", luR(luToDisp(rm.y), 3), { type: "number", step: "any" }) +
        layoutField(`Width (${u})`, "lpRoomW", luR(luToDisp(rm.w), 3), { type: "number", step: "any" }) +
        layoutField(`Depth (${u})`, "lpRoomD", luR(luToDisp(rm.h), 3), { type: "number", step: "any" }) +
        `<div class=\"muted\">Its four walls and label stay in sync with this rectangle.</div>`;
      const applyRect = () => {
        const { w, d } = layoutFloorSize();
        rm.w = Math.max(0.5, rm.w); rm.h = Math.max(0.5, rm.h);
        rm.x = Math.max(0, Math.min(w - rm.w, rm.x));
        rm.y = Math.max(0, Math.min(d - rm.h, rm.y));
        layoutSetRoomRect(rm, luR(rm.x, 3), luR(rm.y, 3), luR(rm.w, 3), luR(rm.h, 3));
      };
      onLayoutInput("lpRoomName", (v) => {
        rm.name = v.slice(0, 40);
        const lbl = (fl.labels || []).find(l => l.roomId === rm.id);
        if (lbl) lbl.text = rm.name;
        drawLayout();
      });
      onLayoutInput("lpRoomX", (v) => { const n = luNum(v); if (n !== null) { rm.x = n; applyRect(); } drawLayout(); renderLayoutItemProps(); });
      onLayoutInput("lpRoomY", (v) => { const n = luNum(v); if (n !== null) { rm.y = n; applyRect(); } drawLayout(); renderLayoutItemProps(); });
      onLayoutInput("lpRoomW", (v) => { const n = luNum(v); if (n !== null && n > 0) { rm.w = n; applyRect(); } drawLayout(); renderLayoutItemProps(); });
      onLayoutInput("lpRoomD", (v) => { const n = luNum(v); if (n !== null && n > 0) { rm.h = n; applyRect(); } drawLayout(); renderLayoutItemProps(); });
      return;
    }
    if (sel.type === "label") {
      const lb = (layoutLabels() || [])[sel.index];
      if (!lb) { layout.sel = null; host.innerHTML = ""; return; }
      host.innerHTML = `<h4>Label</h4>` + layoutField("Text", "lpLabelText", lb.text || "") +
        `<div class=\"muted\">x ${luFmt(lb.x)}, y ${luFmt(lb.y)}</div>`;
      onLayoutInput("lpLabelText", (v) => { lb.text = v.slice(0, 40); drawLayout(); });
      return;
    }
    if (sel.type === "wall" || sel.type === "door") {
      const list = sel.type === "wall" ? layoutWalls() : layoutDoors();
      const s = list[sel.index];
      if (!s) { layout.sel = null; host.innerHTML = ""; return; }
      host.innerHTML = `<h4>${sel.type === "wall" ? "Wall" : "Door"} #${sel.index + 1}</h4>` +
        `<div class=\"muted\">(${luFmt(s[0])}, ${luFmt(s[1])}) to (${luFmt(s[2])}, ${luFmt(s[3])})</div>` +
        `<div class=\"muted\">Press Delete (or Delete selected) to remove it.</div>`;
    }
  }

  function renderLayoutPanel() {
    if (!layout.draft) return;
    buildLayoutFloorSelect();
    renderLayoutFloorProps();
    renderLayoutItemProps();
    renderLayoutDiscovered();
    renderLayoutMsgs();
  }

  function layoutLoadFromFloorplan() {
    const fp = JSON.parse(JSON.stringify(state.floorplan || {}));
    layout.rev = fp.rev || null;
    delete fp.rev;
    fp.dimensions = fp.dimensions || { width_ft: 30, depth_ft: 20, floor_height_ft: 9 };
    fp.floors = fp.floors || [];
    fp.nodes = fp.nodes || {};
    (fp.floors || []).forEach(f => {
      f.walls = f.walls || []; f.doors = f.doors || [];
      f.stairs = f.stairs || []; f.fixtures = f.fixtures || [];
      f.labels = f.labels || []; f.rooms = f.rooms || [];
    });
    layout.draft = fp;
    const ids = fp.floors.map(f => Number(f.id));
    if (!ids.includes(Number(layout.floorId))) layout.floorId = ids.length ? Math.min.apply(null, ids) : null;
    layout.sel = null; layout.pending = null; layout.drag = null; layout.hover = null; layout.dirty = false;
    layout.msgs = { errors: [], warnings: [] };
    const saved = (window.localStorage && localStorage.getItem("spectreLayoutUnits")) || "imperial";
    layout.units = saved === "metric" ? "metric" : "imperial";
    if ($("layoutUnits")) $("layoutUnits").value = layout.units;
    fillLayoutGridOptions();
    renderLayoutPanel();
    drawLayout();
  }

  async function layoutSave() {
    if (!layout.draft) return;
    const btn = $("btnLayoutSave");
    const fp = JSON.parse(JSON.stringify(layout.draft));
    delete fp.rev;
    btn.disabled = true;
    try {
      const res = await fetch("/api/floorplan", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ floorplan: fp, rev: layout.rev })
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        layout.msgs = {
          errors: data.errors || [data.error || ("Save failed (" + res.status + ")")],
          warnings: data.warnings || []
        };
        if (res.status === 409 && data.rev) layout.rev = data.rev;
        renderLayoutPanel();
        showToast(data.error || "Save failed", true);
        return;
      }
      state.floorplan = data.floorplan;
      layout.rev = data.rev || null;
      layout.draft = JSON.parse(JSON.stringify(data.floorplan));
      (layout.draft.floors || []).forEach(f => {
        f.walls = f.walls || []; f.doors = f.doors || []; f.rooms = f.rooms || [];
        f.stairs = f.stairs || []; f.fixtures = f.fixtures || []; f.labels = f.labels || [];
      });
      layout.msgs = { errors: [], warnings: data.warnings || [] };
      layout.dirty = false;
      renderLayoutPanel();
      drawLayout();
      renderAll();
      if (data.models_stale) showToast("Layout saved. The floorplan layout changed - retrain both models (sessions from before the change are ignored).", true);
      else showToast("Layout saved (" + data.floor_count + " floors, " + data.node_count + " nodes).");
    } catch (err) {
      showToast("Save failed: " + err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  function fillLayoutGridOptions() {
    const sel = $("layoutGrid");
    if (!sel) return;
    const opts = GRID_CHOICES[layout.units] || GRID_CHOICES.imperial;
    if (!opts.includes(Number(layout.gridUnit))) layout.gridUnit = opts[1];
    sel.innerHTML = opts.map(v => `<option value="${v}">${v} ${luUnit()}</option>`).join("");
    sel.value = String(layout.gridUnit);
  }

  function initLayoutEditor() {
    const cv = $("layoutCanvas");
    if (!cv) return;
    $("layoutUnits").addEventListener("change", (e) => {
      layout.units = e.target.value === "metric" ? "metric" : "imperial";
      try { localStorage.setItem("spectreLayoutUnits", layout.units); } catch (err) { /* ignore */ }
      fillLayoutGridOptions();
      renderLayoutPanel();
      drawLayout();
    });
    $("layoutGrid").addEventListener("change", (e) => { layout.gridUnit = Number(e.target.value); drawLayout(); });
    $("layoutSnap").addEventListener("change", (e) => { layout.snap = e.target.checked; });
    $("layoutFloor").addEventListener("change", (e) => {
      layout.floorId = Number(e.target.value);
      layout.sel = null; layout.pending = null;
      renderLayoutPanel(); drawLayout();
    });
    document.querySelectorAll("[data-layout-tool]").forEach(b => b.addEventListener("click", () => {
      layout.tool = b.dataset.layoutTool;
      layout.pending = null;
      document.querySelectorAll("[data-layout-tool]").forEach(x => x.classList.toggle("active", x === b));
      drawLayout();
    }));
    $("btnLayoutAddFloor").addEventListener("click", layoutAddFloor);
    $("btnLayoutDelFloor").addEventListener("click", layoutDeleteFloor);
    $("btnLayoutAddNode").addEventListener("click", () => { layoutAddNodeAt(null); renderLayoutPanel(); drawLayout(); });
    $("btnLayoutDelete").addEventListener("click", layoutDeleteSelected);
    $("btnLayoutSave").addEventListener("click", layoutSave);
    $("btnLayoutReload").addEventListener("click", () => {
      if (layout.dirty && !window.confirm("Discard unsaved layout changes?")) return;
      loadFloorplan().then(() => layoutLoadFromFloorplan()).catch(err => showToast(err.message, true));
    });
    cv.addEventListener("pointerdown", onLayoutPointerDown);
    cv.addEventListener("pointermove", onLayoutPointerMove);
    cv.addEventListener("pointerup", onLayoutPointerUp);
    cv.addEventListener("pointerleave", () => { layout.hover = null; drawLayout(); });
    document.addEventListener("keydown", (e) => {
      if (!layoutActive()) return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "Escape") { layout.pending = null; layout.sel = null; renderLayoutPanel(); drawLayout(); }
      if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); layoutDeleteSelected(); }
    });
  }

  // =====================================================================
  // Node discovery & pairing
  // =====================================================================
  // Unpaired nodes are those the collector hears (latest.json, keyed by MAC)
  // whose MAC is not in the floorplan yet. Pairing writes them into the
  // floorplan (persistent); deleting a node in Layout mode un-pairs it.
  async function loadDiscovery() {
    try {
      state.discovery = await apiJson("/api/discovery");
    } catch (err) {
      return; // keep the last snapshot; the panel just stays stale
    }
    renderDiscovery();
    if (layoutActive()) renderLayoutDiscovered();
    renderFirmwareOta();
  }

  function discoverySig() {
    const items = (state.discovery && state.discovery.unpaired) || [];
    return JSON.stringify([state.mode, layout.floorId,
      items.map(d => [d.mac, d.name, d.online, d.links, d.fw, d.ip])]);
  }

  function renderDiscovery() {
    const list = $("discoveredList");
    if (!list) return;
    const sel = $("discoveredFloor");
    if (sel && (!sel.options || !sel.options.length || !sel.innerHTML)) {
      const floors = (state.floorplan && state.floorplan.floors) || [];
      sel.innerHTML = '<option value="">Auto (least populated)</option>' +
        floors.map(f => `<option value="${f.id}">${escHtml(f.name || ("Floor " + f.id))}</option>`).join("");
    }
    if (renderDiscovery._sig === discoverySig()) return;
    renderDiscovery._sig = discoverySig();
    const items = (state.discovery && state.discovery.unpaired) || [];
    const sum = $("discoveredSummary");
    if (sum) sum.textContent = items.length ? (items.length + " waiting") : "none";
    if (!items.length) {
      list.innerHTML = '<div class="empty-msg">No unpaired nodes. Flash a node, give it Wi-Fi + <code>DEST</code> (serial <code>WIFI ...</code> / <code>DEST ip port</code> or <code>POST /config</code>) and it will appear here.</div>';
      return;
    }
    const inLayout = state.mode === "layout";
    list.innerHTML = items.map(d => {
      const meta = [d.fw, d.links ? (d.links + " links") : null, d.ip || null,
                    d.age_s != null ? (Math.round(d.age_s) + "s ago") : null].filter(Boolean).join(" \u00b7 ");
      return '<div class="disc-row">' +
        '<span class="dot ' + (d.online ? "on" : "off") + '"></span>' +
        '<div class="disc-main"><strong>' + escHtml(d.name) + '</strong>' +
        '<span class="disc-mac">' + escHtml(d.mac) + '</span>' +
        (meta ? '<span class="disc-meta">' + escHtml(meta) + '</span>' : '') + '</div>' +
        '<button class="btn btn-sm btn-primary" data-pair="' + escHtml(d.mac) + '" data-name="' + escHtml(d.name) + '"' +
        (inLayout ? ' disabled title="Save or discard the layout edit first"' : '') + '>Pair</button></div>';
    }).join("");
    list.querySelectorAll("[data-pair]").forEach(b => b.addEventListener("click", () => pairDiscovered(b.dataset.pair, b.dataset.name)));
  }

  async function pairDiscovered(mac, name) {
    const sel = $("discoveredFloor");
    const floorVal = sel && sel.value ? Number(sel.value) : null;
    try {
      const res = await apiJson("/api/floorplan/pair", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mac: mac, name: name, floor: floorVal })
      });
      if (res.floorplan) state.floorplan = Object.assign({}, res.floorplan, { rev: res.rev });
      const node = (state.floorplan && state.floorplan.nodes || {})[res.node_id] || {};
      showToast((res.already ? "Already paired as " : "Paired as ") + res.node_id +
        (node.floor ? " on " + floorName(node.floor) : "") + " \u2014 open Layout to position it.");
      if (res.models_stale) showToast("Layout changed - retrain both models when you are done (older sessions are ignored).", true);
      await loadDiscovery();
      renderAll();
    } catch (err) {
      showToast("Pair failed: " + err.message, true);
    }
  }

  function floorName(fid) {
    const f = ((state.floorplan && state.floorplan.floors) || []).find(x => Number(x.id) === Number(fid));
    return f ? (f.name || ("Floor " + f.id)) : ("floor " + fid);
  }

  // ---- pairing from inside the Layout editor (edits the draft, saved with the layout) ----
  function renderLayoutDiscovered() {
    const host = $("layoutDiscovered");
    if (!host || !layout.draft) return;
    const items = (state.discovery && state.discovery.unpaired) || [];
    const fl = layoutFloor();
    const head = "<h4>Discovered nodes</h4>";
    if (!items.length) {
      host.innerHTML = head + '<div class="muted">The collector is not hearing any unpaired nodes right now.</div>';
      return;
    }
    host.innerHTML = head +
      '<div class="muted">Add places a node on this floor; drag it, then <strong>Save layout</strong>.</div>' +
      items.map(d => '<div class="disc-row"><span class="dot ' + (d.online ? "on" : "off") + '"></span>' +
        '<div class="disc-main"><strong>' + escHtml(d.name) + '</strong>' +
        '<span class="disc-mac">' + escHtml(d.mac) + '</span></div>' +
        '<button class="btn btn-sm btn-ghost" data-lpair="' + escHtml(d.mac) + '" data-lname="' + escHtml(d.name) + '">Add</button></div>').join("");
    host.querySelectorAll("[data-lpair]").forEach(b => b.addEventListener("click", () => layoutPairDiscovered(b.dataset.lpair, b.dataset.lname)));
  }

  function layoutUniqueId(name) {
    const base = String(name || "node").toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 24) || "node";
    const used = new Set(Object.keys((layout.draft && layout.draft.nodes) || {}));
    if (!used.has(base)) return base;
    for (let i = 2; i < 1000; i++) { const c = base + "-" + i; if (!used.has(c)) return c; }
    return base + "-x";
  }
  function layoutFreeSpot(w, d, sameFloor, clearance) {
    clearance = clearance || 1.5;
    const fracs = [0.5, 0.35, 0.65, 0.25, 0.75, 0.2, 0.8, 0.15, 0.85];
    let best = { x: luR(w / 2), y: luR(d / 2) }, bestD = -1;
    for (const fy of fracs) {
      for (const fx of fracs) {
        const x = w * fx, y = d * fy;
        const dist = sameFloor.length ? Math.min.apply(null, sameFloor.map(n => Math.hypot(n.x - x, n.y - y))) : 999;
        if (dist >= clearance) return { x: luR(x), y: luR(y) };
        if (dist > bestD) { bestD = dist; best = { x: luR(x), y: luR(y) }; }
      }
    }
    return best;
  }
  function layoutPairDiscovered(mac, name) {
    const fl = layoutFloor();
    if (!fl || !layout.draft) return;
    const nodes = layout.draft.nodes;
    const macL = String(mac || "").toLowerCase();
    if (Object.values(nodes).some(n => String(n.mac || "").toLowerCase() === macL)) {
      showToast("That MAC is already on the floorplan.", true);
      return;
    }
    const id = layoutUniqueId(name);
    const { w, d } = layoutFloorSize(fl);
    const sameFloor = Object.values(nodes).filter(n => Number(n.floor) === Number(fl.id));
    const spot = layoutFreeSpot(w, d, sameFloor);
    nodes[id] = {
      id: id, label: String(name || id).slice(0, 40), mac: macL, kind: "mesh",
      floor: Number(fl.id), x: spot.x, y: spot.y,
      z: luR(Number(fl.z_base || 0) + 3, 2), z_offset_ft: 3, link: true, heatmap_floors: [], notes: ""
    };
    layout.sel = { type: "node", id: id };
    layout.dirty = true;
    renderLayoutPanel();
    drawLayout();
    showToast("Added " + id + " \u2014 drag it into place, then Save layout.");
  }

  // =====================================================================
  // Firmware: browser flashing (ESP Web Tools), USB provisioning, LAN OTA
  // =====================================================================
  const serialLink = { port: null, reader: null, writer: null, reading: false };
  const fwState = { status: null, info: null, busy: {} };

  function fwLog(line) {
    const el = $("fwLog");
    if (!el) return;
    el.textContent = (el.textContent ? el.textContent + "\n" : "") + line;
    el.scrollTop = el.scrollHeight;
  }

  function fwUsbSupported() {
    return ("serial" in navigator) && window.isSecureContext !== false;
  }

  async function loadFirmware() {
    if (typeof document !== "undefined" && document.hidden) return;  // no probing from a background tab
    try {
      const st = await apiJson("/api/firmware/status");
      fwState.status = st;
      if (!fwState.info) {
        try { fwState.info = await apiJson("/api/info"); } catch (err) { /* optional */ }
      }
      try { fwState.nodes = (await apiJson("/api/firmware/nodes")).nodes || []; } catch (err) { /* optional */ }
      try {
        const sp = await apiJson("/api/serial/ports");
        fwState.ports = sp.ports || [];
        fwState.esptool = !!sp.esptool;
      } catch (err) { /* optional */ }
      renderFirmware();
    } catch (err) { /* keep previous state */ }
  }

  function renderFirmware() {
    const st = fwState.status;
    const head = $("fwStatusText");
    if (!head) return;
    head.textContent = st && st.version ? ("firmware v" + st.version) : "no firmware build on the server";
    const host = $("fwFlashButtons");
    const note = $("fwFlashNote");
    const usbOk = fwUsbSupported();
    if (!st || !st.version) {
      host.innerHTML = "";
      note.textContent = "Build the images once on the server: tools/build-firmware.sh (writes firmware/builds/vX.Y/*-merged.bin and *-ota.bin).";
    } else if (!usbOk) {
      host.innerHTML = "";
      note.textContent = "Browser flashing and USB provisioning need Chrome or Edge on a secure page: open the viewer at http://localhost:" +
        (location.port || "8090") + " on this PC (or serve it over HTTPS). Over Wi-Fi OTA still works below.";
    } else {
      host.innerHTML = Object.values(st.variants || {}).map(v => v.merged
        ? "<esp-web-install-button manifest=\"/api/firmware/manifest?variant=" + encodeURIComponent(v.key) + "\">" +
          "<button slot=\"activate\" class=\"btn btn-sm btn-primary\">Flash " + escHtml(v.label) + "</button>" +
          "<span slot=\"unsupported\" class=\"muted\">Not supported in this browser</span>" +
          "<span slot=\"not-allowed\" class=\"muted\">Needs a secure page</span></esp-web-install-button>"
        : "<span class=\"muted\">" + escHtml(v.label) + ": no image built</span>").join("");
      note.textContent = "Plug the board in over USB, pick its model, then follow the browser dialog. A fresh flash erases the board's settings - provision it in step 2.";
    }
    $("btnSerialConnect").disabled = !usbOk;
    if (fwState.info && $("fwDest") && !$("fwDest").value) {
      const ip = (fwState.info.lan_ips || [])[0];
      if (ip) $("fwDest").value = ip;
    }
    renderFirmwareOta();
    renderServerSerialUi();
  }

  function renderFirmwareOta() {
    const host = $("fwOtaList");
    if (!host) return;
    const st = fwState.status;
    const live = Object.values((state.live && state.live.nodes) || {}).filter(n => (n.kind || "mesh") === "mesh");
    const rows = (fwState.nodes && fwState.nodes.length)
      ? fwState.nodes
      : live.map(n => ({ id: n.id, label: n.label, online: !!n.online, reachable: null, fw: n.fw, board: null }));
    const sig = JSON.stringify([rows.map(r => [r.id, !!r.online, r.reachable, r.fw, r.board, r.reset, r.label]), fwState.busy, st && st.target_fw]);
    if (renderFirmwareOta._sig === sig) return;
    renderFirmwareOta._sig = sig;
    if (!st || !st.target_fw) { host.innerHTML = '<div class="muted">No firmware build on the server yet.</div>'; return; }
    if (!Object.values(st.variants || {}).some(v => v.ota)) {
      host.innerHTML = '<div class="muted">No OTA images built yet (tools/build-firmware.sh).</div>';
      return;
    }
    if (!rows.length) { host.innerHTML = '<div class="muted">No paired nodes yet - pair a discovered node first.</div>'; return; }
    host.innerHTML = rows.map(r => {
      const busy = !!fwState.busy[r.id];
      const unreachable = r.reachable === false;
      const fwText = r.reachable ? (r.fw || "unknown") : (r.fw || "no firmware reported");
      const meta = [fwText,
                    r.board ? ("board " + r.board) : null,
                    r.reset ? ("last reset " + r.reset) : null,
                    unreachable ? "no HTTP answer (old firmware or wrong DEST?)" : null,
                    (r.online || r.reachable) ? null : "offline"].filter(Boolean).join(" \u00b7 ");
      const upToDate = r.reachable === true && String(r.fw || "") === st.target_fw;
      const canUpdate = r.reachable === true && !upToDate && !busy;
      return '<div class="disc-row"><span class="dot ' + ((r.online || r.reachable) ? "on" : "off") + '"></span>' +
        '<div class="disc-main"><strong>' + escHtml(r.label || r.id) + '</strong>' +
        '<span class="disc-meta">' + escHtml(meta) + '</span></div>' +
        (upToDate ? '<span class="muted">up to date</span>'
          : '<button class="btn btn-sm btn-primary" data-ota="' + escHtml(r.id) + '"' + (canUpdate ? '' : ' disabled') + '>' +
            (busy ? 'Updating\u2026' : (unreachable ? 'Unreachable' : 'Update')) + '</button>') +
        '</div>';
    }).join("");
    host.querySelectorAll("[data-ota]").forEach(b => b.addEventListener("click", () => otaUpdate(b.dataset.ota)));
    const sel = $("fwCustomNode");
    if (sel) {
      const prev = sel.value;
      sel.innerHTML = rows.map(r => `<option value="${escHtml(r.id)}">${escHtml(r.label || r.id)}${(r.online || r.reachable) ? "" : " (offline)"}</option>`).join("") || '<option value="">no paired nodes</option>';
      if (prev) sel.value = prev;
    }
  }

  async function otaUpdate(nodeId) {
    if (fwState.busy[nodeId]) return;
    fwState.busy[nodeId] = true;
    renderFirmwareOta();
    showToast("Updating " + nodeId + " over Wi-Fi \u2014 keep it powered, this takes a minute\u2026");
    try {
      const res = await apiJson("/api/firmware/ota", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: nodeId })
      });
      showToast(nodeId + " updated: " + (res.fw_before || "?") + " \u2192 " + (res.fw_after || "?"));
    } catch (err) {
      showToast("Update failed for " + nodeId + ": " + err.message, true);
    } finally {
      delete fwState.busy[nodeId];
      loadFirmware();
      pollLive();
    }
  }

  // ---- USB serial provisioning (Web Serial, 115200 baud, same commands as the CLI) ----
  async function serialConnect() {
    if (!fwUsbSupported()) { showToast("USB serial needs Chrome/Edge on a secure page (http://localhost:8090).", true); return; }
    try {
      serialLink.port = await navigator.serial.requestPort();
      await serialLink.port.open({ baudRate: 115200 });
      serialLink.writer = serialLink.port.writable.getWriter();
      serialLink.reading = true;
      serialReadLoop();
      $("btnSerialSend").disabled = false;
      $("btnSerialStatus").disabled = false;
      $("btnSerialClose").disabled = false;
      fwLog("\u2014 connected \u2014");
    } catch (err) {
      serialLink.port = null;
      showToast("Serial connect failed: " + err.message, true);
    }
  }

  async function serialReadLoop() {
    const dec = new TextDecoder();
    let buf = "";
    while (serialLink.port && serialLink.port.readable && serialLink.reading) {
      serialLink.reader = serialLink.port.readable.getReader();
      try {
        for (;;) {
          const chunk = await serialLink.reader.read();
          if (chunk.done) break;
          buf += dec.decode(chunk.value, { stream: true });
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (line) fwLog(line);
          }
        }
      } catch (err) { /* port closed while reading */ }
      finally { try { serialLink.reader.releaseLock(); } catch (e) { /* ignore */ } }
    }
  }

  async function serialWrite(text, delayMs) {
    if (!serialLink.writer) throw new Error("serial not connected");
    await serialLink.writer.write(new TextEncoder().encode(text));
    if (delayMs) await new Promise(r => setTimeout(r, delayMs));
  }

  async function serialProvision() {
    const ssid = $("fwSsid").value.trim();
    const pass = $("fwPass").value;
    const name = $("fwName").value.trim();
    const dest = $("fwDest").value.trim();
    const port = $("fwPort").value.trim() || "41235";
    if (!ssid) { showToast("Enter the Wi-Fi SSID first.", true); return; }
    if (!dest) { showToast("Enter this PC's address as the server (destination).", true); return; }
    try {
      await serialWrite("WIFI " + ssid + "\t" + pass + "\n", 200);
      if (name) await serialWrite("NAME " + name + "\n", 200);
      await serialWrite("DEST " + dest + " " + port + "\n", 200);
      await serialWrite("STATUS\n", 0);
      showToast("Sent Wi-Fi, name and server address \u2014 check the log below.");
    } catch (err) {
      showToast("Serial send failed: " + err.message, true);
    }
  }

  async function serialReadStatus() {
    try { await serialWrite("STATUS\n", 0); } catch (err) { showToast("Serial send failed: " + err.message, true); }
  }

  async function serialClose() {
    serialLink.reading = false;
    try { if (serialLink.reader) await serialLink.reader.cancel(); } catch (e) { /* ignore */ }
    try { if (serialLink.writer) { serialLink.writer.releaseLock(); serialLink.writer = null; } } catch (e) { /* ignore */ }
    try { if (serialLink.port) { await serialLink.port.close(); serialLink.port = null; } } catch (e) { /* ignore */ }
    $("btnSerialSend").disabled = true;
    $("btnSerialStatus").disabled = true;
    $("btnSerialClose").disabled = true;
    fwLog("\u2014 disconnected \u2014");
  }

  function initFirmwareUi() {
    if (!$("btnSerialConnect")) return;
    $("btnSerialConnect").addEventListener("click", serialConnect);
    $("btnSerialSend").addEventListener("click", serialProvision);
    $("btnSerialStatus").addEventListener("click", serialReadStatus);
    $("btnSerialClose").addEventListener("click", serialClose);
    $("btnServerSend").addEventListener("click", serverProvision);
    $("btnServerFlash").addEventListener("click", serverFlash);
    $("btnAddCustomFlasher").addEventListener("click", addCustomFlasher);
    $("btnCustomOta").addEventListener("click", customOta);
    renderCustomFlashers();
    if (navigator.serial && navigator.serial.addEventListener) {
      navigator.serial.addEventListener("disconnect", () => { if (serialLink.port) serialClose(); });
    }
  }


  // ---- try a build from someone else: custom manifest URL (USB) / custom OTA URL ----
  function fwCustomFlashers() {
    try {
      const arr = JSON.parse(localStorage.getItem("spectreCustomFlashers") || "[]");
      return Array.isArray(arr) ? arr.filter(u => typeof u === "string" && /^https?:\/\//.test(u)) : [];
    } catch (err) { return []; }
  }
  function renderCustomFlashers() {
    const host = $("fwCustomFlashers");
    if (!host) return;
    const urls = fwCustomFlashers();
    host.innerHTML = urls.map((u, i) =>
      "<esp-web-install-button manifest=\"" + escHtml(u) + "\">" +
      "<button slot=\"activate\" class=\"btn btn-sm btn-ghost\">Flash: " + escHtml((u.split("/").pop() || u).slice(0, 32)) + "</button>" +
      "<span slot=\"unsupported\" class=\"muted\">Not supported</span></esp-web-install-button>" +
      "<button class=\"btn btn-sm btn-ghost\" data-rmflasher=\"" + i + "\" title=\"Remove this flasher\">&#x2715;</button>").join("");
    host.querySelectorAll("[data-rmflasher]").forEach(b => b.addEventListener("click", () => {
      const next = fwCustomFlashers().filter((_, idx) => idx !== Number(b.dataset.rmflasher));
      try { localStorage.setItem("spectreCustomFlashers", JSON.stringify(next)); } catch (err) { /* ignore */ }
      renderCustomFlashers();
    }));
  }
  function addCustomFlasher() {
    const url = $("fwCustomManifest").value.trim();
    if (!/^https?:\/\//.test(url)) { showToast("Enter a manifest URL starting with http(s)://", true); return; }
    const urls = fwCustomFlashers();
    if (!urls.includes(url)) urls.push(url);
    try { localStorage.setItem("spectreCustomFlashers", JSON.stringify(urls)); } catch (err) { /* ignore */ }
    $("fwCustomManifest").value = "";
    renderCustomFlashers();
    showToast("Flasher added - press its button to flash a board over USB.");
  }
  async function customOta() {
    const nodeId = $("fwCustomNode").value;
    const url = $("fwCustomOtaUrl").value.trim();
    if (!nodeId) { showToast("Pick a node first.", true); return; }
    if (!/^https?:\/\//.test(url)) { showToast("Enter an OTA image URL starting with http(s)://", true); return; }
    if (fwState.busy[nodeId]) return;
    fwState.busy[nodeId] = true;
    renderFirmwareOta();
    showToast("Pushing a custom image to " + nodeId + " over Wi-Fi - keep it powered...");
    try {
      const res = await apiJson("/api/firmware/ota", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node: nodeId, url: url })
      });
      showToast(nodeId + ": " + (res.fw_before || "?") + " \u2192 " + (res.fw_after || "?"));
    } catch (err) {
      showToast("Custom OTA failed: " + err.message, true);
    } finally {
      delete fwState.busy[nodeId];
      loadFirmware();
      pollLive();
    }
  }


  // ---- server-side USB serial + esptool flashing (works in any browser, no Web Serial) ----
  function renderServerSerialUi() {
    const ports = fwState.ports || [];
    const opts = ports.map(p => {
      const label = p.port + (p.model ? " \u2014 " + p.model : "") + (p.serial ? " (" + p.serial + ")" : "") + (p.accessible ? "" : " [no permission]");
      return '<option value="' + escHtml(p.port) + '">' + escHtml(label) + '</option>';
    }).join("");
    ["fwServerPort", "fwFlashPort"].forEach(id => {
      const sel = $(id);
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = opts || '<option value="">no USB serial device found</option>';
      if (prev) sel.value = prev;
    });
    const vsel = $("fwFlashVariant");
    if (vsel) {
      const prev = vsel.value;
      const variants = Object.values((fwState.status && fwState.status.variants) || {}).filter(v => v.merged);
      vsel.innerHTML = variants.map(v => '<option value="' + escHtml(v.key) + '">' + escHtml(v.label) + '</option>').join("") || '<option value="">no image built</option>';
      if (prev) vsel.value = prev;
    }
    const note = $("fwServerFlashNote");
    if (note) {
      if (!ports.length) note.textContent = "no USB serial device found on the server";
      else if (!fwState.esptool) note.textContent = "esptool not found on the server (install the arduino-cli ESP32 core)";
      else note.textContent = "";
    }
    const send = $("btnServerSend"), fl = $("btnServerFlash");
    if (send) send.disabled = !ports.length;
    if (fl) fl.disabled = !ports.length || !fwState.esptool;
  }

  function provisionLines() {
    const ssid = $("fwSsid").value.trim();
    const pass = $("fwPass").value;
    const name = $("fwName").value.trim();
    const dest = $("fwDest").value.trim();
    const port = $("fwPort").value.trim() || "41235";
    if (!ssid) { showToast("Enter the Wi-Fi SSID first.", true); return null; }
    if (!dest) { showToast("Enter this PC's address as the server (destination).", true); return null; }
    let text = "WIFI " + ssid + "\t" + pass + "\n";
    if (name) text += "NAME " + name + "\n";
    text += "DEST " + dest + " " + port + "\n";
    text += "STATUS\n";
    return text;
  }

  async function serverProvision() {
    const text = provisionLines();
    if (!text) return;
    const port = $("fwServerPort").value;
    if (!port) { showToast("Pick a server serial port.", true); return; }
    try {
      const res = await apiJson("/api/serial/send", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ port: port, text: text, wait_ms: 2500 })
      });
      fwLog("[server] sent " + res.bytes_sent + " bytes to " + port);
      if (res.output) res.output.split(/\r?\n/).forEach(l => { if (l.trim()) fwLog(l); });
      showToast("Sent Wi-Fi, name and server address via the server - check the log below.");
    } catch (err) {
      showToast("Server serial failed: " + err.message, true);
    }
  }

  async function serverFlash() {
    const port = $("fwFlashPort").value;
    const variant = $("fwFlashVariant").value;
    if (!port) { showToast("Pick a serial port.", true); return; }
    if (!variant) { showToast("Pick a board.", true); return; }
    if (!window.confirm("Flash " + variant + " to " + port + "? This erases the board's settings.")) return;
    const btn = $("btnServerFlash");
    btn.disabled = true;
    fwLog("[server] flashing " + variant + " to " + port + " ...");
    showToast("Flashing over USB via the server - keep the board connected...");
    try {
      const res = await apiJson("/api/firmware/flash", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ port: port, variant: variant })
      });
      if (res.log) res.log.split(/\r?\n/).forEach(l => fwLog("  " + l));
      fwLog("[server] flash OK (" + res.image + ")");
      showToast("Flashed " + variant + " - now set Wi-Fi in step 2.");
    } catch (err) {
      fwLog("[server] flash FAILED: " + err.message);
      showToast("Flash failed: " + err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  window.addEventListener("resize", renderAll);

  (async function init() {
    try {
      await loadFloorplan();
      initLayoutEditor();
      initFirmwareUi();
      loadFirmware();
      setInterval(loadFirmware, 15000);
      try {
        const rr = await apiJson("/api/roster");
        state.roster = rr.roster || [];
      } catch (err) { state.roster = []; }
      loadCustomSubjects();
      if (!state.selSubject && state.roster.length) selectSubject(state.roster[0].name);
      renderRosterChips();
      renderStagedList();
      renderGuidedPanel();
      await loadSessions();
      await loadModelStatus();
      setInterval(loadModelStatus, 1500);
      loadDiscovery();
      setInterval(loadDiscovery, 2000);
      updateTargetReadout();
      await pollLive();
      setInterval(pollLive, 220);
    } catch (err) {
      showToast("Init error: " + err.message, true);
    }
  })();
})();
