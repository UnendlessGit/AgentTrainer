// AgentTrainer website — live release info and the rise-in reveal.

(function () {
	"use strict";

	var REPO = "UnendlessGit/AgentTrainer";

	// Used when the GitHub API can't be reached (offline, rate-limited, file://).
	var FALLBACK = {
		tag_name: "v1.11.3",
		published_at: "2026-12-04T11:00:50Z",
		html_url: "https://github.com/UnendlessGit/AgentTrainer/releases/tag/v1.11.3",
		assets: [{ name: "AgentTrainer-1.11.3.dmg", browser_download_url: "https://github.com/UnendlessGit/AgentTrainer/releases/download/v1.11.3/AgentTrainer-1.11.3.dmg" }]
	};

	function dmgOf(release) {
		for (var i = 0; i < release.assets.length; i++) {
			if (/\.dmg$/i.test(release.assets[i].name)) return release.assets[i];
		}
		return null;
	}

	function applyRelease(latest) {
		if (!latest) return;
		var dmg = dmgOf(latest);

		var hrefs = [document.getElementById("downloadHero")];
		for (var i = 0; i < hrefs.length; i++) {
			if (hrefs[i] && dmg) hrefs[i].href = dmg.browser_download_url;
		}

		document.getElementById("downloadFine").textContent =
			latest.tag_name + " · free DMG · signed · keeps its permissions across updates";
	}

	function loadRelease() {
		fetch("https://api.github.com/repos/" + REPO + "/releases?per_page=1", { headers: { Accept: "application/vnd.github+json" } })
			.then(function (r) { return r.ok ? r.json() : Promise.reject(r.status); })
			.then(function (data) {
				if (!Array.isArray(data) || data.length === 0) throw new Error("empty");
				applyRelease(data.filter(function (r) { return !r.draft; })[0]);
			})
			.catch(function () { applyRelease(FALLBACK); });
	}

	// The app's riseIn: content rises 10 pt and fades in, staggered by data-delay.
	function reveals() {
		var els = Array.prototype.slice.call(document.querySelectorAll(".rise"));
		var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
		if (reduced || !("IntersectionObserver" in window)) {
			els.forEach(function (el) { el.classList.add("shown"); });
			return;
		}
		var io = new IntersectionObserver(function (entries) {
			entries.forEach(function (entry) {
				if (!entry.isIntersecting) return;
				var el = entry.target;
				var delay = parseFloat(el.getAttribute("data-delay") || "0");
				setTimeout(function () { el.classList.add("shown"); }, delay * 1000);
				io.unobserve(el);
			});
		}, { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
		els.forEach(function (el) { io.observe(el); });
	}

	document.addEventListener("DOMContentLoaded", function () {
		loadRelease();
		reveals();
	});
})();
