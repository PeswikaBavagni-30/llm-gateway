// k6 run loadtest/k6.js   (BASE_URL defaults to http://localhost:8080)
// Ramps to ~1.2K req/s of mixed traffic and checks gateway overhead via the x-gateway-overhead-ms header.
import http from "k6/http";
import { check } from "k6";
import { Trend, Rate } from "k6/metrics";

const BASE = __ENV.BASE_URL || "http://localhost:8080";
const overhead = new Trend("gateway_overhead_ms", true);
const cacheHit = new Rate("cache_hit");

const FAQ = ["How do I reset my password?", "how can I reset my password", "What is your refund policy?",
  "what's the refund policy", "How do I cancel my subscription?", "What are your support hours?",
  "Do you ship internationally?", "how can i cancel my subscription"];
const OTHER = ["Write a python function to merge two sorted lists.", "Compare the trade-offs of REST vs gRPC.",
  "Summarize the benefits of unit testing.", "Explain this exception: KeyError: 'id'"];
const KEYS = ["gw-demo-support", "gw-demo-search"];

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate", startRate: 100, timeUnit: "1s",
      preAllocatedVUs: 400, maxVUs: 3000,
      stages: [{ target: 600, duration: "30s" }, { target: 1200, duration: "30s" }, { target: 1200, duration: "60s" }],
    },
  },
  thresholds: { gateway_overhead_ms: ["p(99)<10"], http_req_failed: ["rate<0.01"] },
};

export default function () {
  const pool = Math.random() < 0.65 ? FAQ : OTHER;
  const prompt = pool[Math.floor(Math.random() * pool.length)] + (pool === OTHER ? ` #${Math.floor(Math.random() * 1e6)}` : "");
  const res = http.post(`${BASE}/v1/chat/completions`,
    JSON.stringify({ model: "auto", messages: [{ role: "user", content: prompt }] }),
    { headers: { "Content-Type": "application/json", Authorization: `Bearer ${KEYS[__VU % 2]}` } });
  check(res, { "status 200": (r) => r.status === 200 });
  if (res.status === 200) {
    overhead.add(parseFloat(res.headers["X-Gateway-Overhead-Ms"]));
    cacheHit.add(res.headers["X-Gateway-Cache"] !== "miss");
  }
}
