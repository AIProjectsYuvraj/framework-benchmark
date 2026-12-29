// Calculations for the page, kept apart from the drawing code so they can be tested (tests/test_live.py).

// "100,000" -> 100000. Null unless it is a whole number from 1 to a trillion.
function parseRuns(text) {
  const clean = String(text).replace(/[,\s]/g, "");
  const n = /^\d+$/.test(clean) ? Number(clean) : 0;
  return n >= 1 && n <= 1e12 ? n : null;
}

// Cost in dollars and waiting time in hours for a number of runs, and the difference from the plain loop.
function monthly(metrics, runs) {
  const cost = (m) => m?.cost_per_1k ? m.cost_per_1k.total * runs / 1000 : null;
  const hours = (m) => m?.avg_wall_ms != null ? m.avg_wall_ms * runs / 3600000 : null;
  const diff = (a, b) => a == null || b == null ? null : a - b;
  return Object.fromEntries(Object.entries(metrics).map(([fw, m]) => [fw, {
    cost: cost(m), costDiff: diff(cost(m), cost(metrics.plain)), hours: hours(m), hoursDiff: diff(hours(m), hours(metrics.plain)) }]));
}

// How many of those runs would crash or answer wrongly, at this run's success rate.
function failedRuns(metrics, runs) {
  return Object.fromEntries(Object.entries(metrics).map(([fw, m]) => [fw, m.success_rate == null ? null : Math.round(runs * (100 - m.success_rate) / 100)]));
}

// What happens when a tool fails, from the counts in error_handling.
function toolFailure(e) {
  const stopped = e.stopped || 0, told = e.count - stopped, parts = [];
  if (stopped) parts.push("stops the whole run" + (told ? ` ${stopped} of ${e.count} times` : ""));
  if (told) {
    parts.push(e.message_passed === told ? "passes the error message on" : e.message_passed ? `passes the message on ${e.message_passed} of ${told} times` : "hides the error message");
    parts.push(e.flagged ? `flags it as an error (is_error) ${e.flagged}/${told}` : "does not flag it as an error");
  }
  return parts.join(", ");
}

// Steps for reading: gaps under 10 ms are left out, and the same step twice in a row becomes one with a count.
function groupSteps(stages) {
  const out = [];
  for (const s of stages) {
    if (s.kind === "framework" && s.ms < 10 && !s.running) continue;
    const last = out[out.length - 1];
    if (last && last.kind === s.kind && last.label === s.label) { last.ms += s.ms; last.count += 1; last.running = s.running; }
    else out.push({ ...s, count: 1 });
  }
  return out;
}

if (typeof module !== "undefined") module.exports = { parseRuns, monthly, failedRuns, toolFailure, groupSteps };
