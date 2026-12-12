import { mount } from "svelte";
import App from "./App.svelte";
import { registerServiceWorker } from "./sw";
import "./styles.css";

void registerServiceWorker();
mount(App, { target: document.getElementById("root")! });
