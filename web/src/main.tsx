import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import "./styles/global.css";
import "./styles/app.css";
import { App } from "./App";
import { connect } from "./lib/store";
import { initTts } from "./lib/tts";
import { initHandTap } from "./lib/handTap";

connect();
initTts();
initHandTap();
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
