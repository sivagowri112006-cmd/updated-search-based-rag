/*
 * Centralized Copy & Configuration for GiggleBot Web LLM
 */
export const COPY = {
  brandName: "GIGGLEBOT",
  brandTag: "GB",
  modelLabels: {
    "qwen/qwen3.8-27b": "Qwen 3.8 27B — Fast Web Chat (Best)",
    "openai/gpt-oss-120b": "GPT-OSS 120B — Deep Reasoning",
    "openai/gpt-oss-20b": "GPT-OSS 20B — Compact Reasoning",
    "allam-2-7b": "ALLaM 2 7B — Bilingual",
    "llama-3.3-70b-versatile": "Llama 3.3 70B — General Chat",
    "llama-3.1-8b-instant": "Llama 3.1 8B — Instant Chat",
  },
  buddies: {
    "Beep-Boop Bob": {
      code: "BOT",
      role: "Goofy robot",
      blurb: "Friendly robot buddy using BEEP-BOOP humor and live web facts.",
    },
    "Professor Dino": {
      code: "DINO",
      role: "Clumsy T-Rex",
      blurb: "Tiny-armed dino who explains web search results with ROAR fun.",
    },
    "Captain Sparkle": {
      code: "HERO",
      role: "Unicorn superhero",
      blurb: "High-energy coach turning multi-site answers into clear stories.",
    },
    "Sir Ribbit": {
      code: "FROG",
      role: "Pond wizard",
      blurb: "Playful frog wizard summarizing websites in simple words.",
    },
  },
  chatSuggestions: [
    "What are the latest discoveries from the James Webb Space Telescope?",
    "Why do penguins' feet not freeze on ice?",
    "Compare Python and JavaScript for a beginner",
  ],
  docSuggestions: [
    "Summarize the key points from my uploaded files",
    "Combine my files with live web search to explain this topic",
    "Create 3 practice questions from my files",
  ],
  surprisePrompts: [
    "What is the newest mission NASA launched or planned recently?",
    "If animals could talk, which one would be the biggest drama queen and why?",
    "How do airplanes stay in the sky? Search science sites and explain simply.",
    "What are 3 weird deep-sea creatures scientists actually discovered?",
  ],
};
