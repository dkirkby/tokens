// Entry: load the snapshot, then build the shell around one session state kept
// in step with the URL hash.

import "./styles.css";
import { isVocab, loadSnapshot } from "./model/snapshot";
import type { Domain } from "./model/types";
import { DOMAIN_IDS, formatHash, parseHash, Store, type Bounds, type DomainId } from "./state";
import { mountAct1 } from "./view/act1";
import { mountAct2 } from "./view/act2";
import { mountAct3 } from "./view/act3";
import { mountActs } from "./view/acts";
import { buildShell } from "./view/shell";
import { Strip } from "./view/strip";

const root = document.getElementById("app")!;

loadSnapshot()
  .then(({ domains }) => {
    const byId = new Map<string, Domain>([...domains].map(([id, d]) => [id as string, d]));
    const per = <T,>(f: (d: Domain) => T) => Object.fromEntries(DOMAIN_IDS.map((id) => [id, f(byId.get(id)!)])) as Record<DomainId, T>;
    const bounds: Bounds = {
      streams: per((d) => d.streams.length),
      cuts: per((d) => d.tokenizations.map((t) => t.name)),
      tokens: (domain, cut, stream) => {
        const t = byId.get(domain)!.tokenizations.find((x) => x.name === cut);
        if (!t) return 0;
        return isVocab(t) ? t.streams[stream].ids.length : t.n_tokens;
      },
    };

    const store = new Store(parseHash(location.hash, bounds));
    const shell = buildShell(store, byId);
    const strip = new Strip(store, byId);
    const bodies = mountActs(shell, strip, store);
    mountAct1(bodies[1].panels[1], bodies[1].panels[2], store, byId, strip);
    mountAct2(bodies[2].panels[1], bodies[2].panels[2], bodies[2].panels[3], store, byId);
    mountAct3(bodies[3].panels.slice(1), bodies[3].cards, store, byId);
    root.replaceWith(shell.el);

    // The hash follows the state without adding history entries (a lecture
    // clicks a lot); a pasted or edited hash sets the state.
    const write = () => {
      const want = formatHash(store.get());
      if (location.hash !== want) history.replaceState(null, "", want);
    };
    store.subscribe(write);
    write();
    addEventListener("hashchange", () => store.set(parseHash(location.hash, bounds), "hash"));
  })
  .catch((err: unknown) => {
    root.textContent = `Could not load the snapshot: ${String(err)}`;
  });
