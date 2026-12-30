"""Streamlit interface of the demo. Launch with ``alzprog demo``.

Written for people who do not know the project: plain words, scores out of 100.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from alzprog.config import load_config
from alzprog.demo import core

RESULTS = Path(__file__).resolve().parents[3] / "docs" / "results"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#9aa7b5", "#191919", "#666666"
EXAMS = {"mri": "IRM", "pet": "PET", "cog": "Tests de mémoire", "clin": "Profil", "csf": "Ponction lombaire"}
EXAM_HELP = {
    "mri": "la taille de plusieurs zones du cerveau",
    "pet": "l'activité du cerveau et les dépôts amyloïdes",
    "cog": "la mémoire, le raisonnement et l'autonomie",
    "clin": "l'âge, le sexe, les études et le gène APOE4",
    "csf": "des protéines liées à la maladie (amyloïde et tau)",
}
WITHOUT = {"mri": "l'IRM", "pet": "le PET", "cog": "les tests de mémoire", "clin": "le profil", "csf": "la ponction lombaire"}
MEASURES = {
    "Hippocampus": "Hippocampe", "Entorhinal": "Cortex entorhinal", "Fusiform": "Gyrus fusiforme",
    "MidTemp": "Lobe temporal moyen", "Ventricles": "Ventricules", "WholeBrain": "Cerveau entier",
    "FDG": "Activité du cerveau (FDG)", "AV45": "Dépôts amyloïdes (AV45)", "MMSE": "MMSE (sur 30)",
    "CDRSB": "CDR-SB (sur 18)", "ADAS11": "ADAS 11", "ADAS13": "ADAS 13", "RAVLT_immediate": "Mémoire des mots (RAVLT)",
    "FAQ": "Autonomie (FAQ)", "MOCA": "MoCA (sur 30)", "AGE_VISIT": "Âge", "SEX_MALE": "Sexe masculin (1 = oui)",
    "PTEDUCAT": "Années d'études", "APOE4": "Copies du gène APOE4", "ABETA": "Amyloïde (Aβ42)", "TAU": "Tau", "PTAU": "Tau phosphorylée",
}


def points(score: float) -> int:
    """Score out of 100, as shown everywhere in the interface."""
    return round(100 * score)


def patient_names(b: core.DemoBundle) -> dict[str, str]:
    """Readable name of each patient. The four typical cases come first; names never hint at the outcome."""
    first = list(core.example_patients(b).values())
    ids = [*first, *[s for s in b.patients.index if s not in set(first)]]
    last = b.cohort.history.sort_values("month").groupby("subject_id").last()
    names = {}
    for i, sid in enumerate(ids, start=1):
        age, male = last.loc[sid].get("AGE_VISIT"), last.loc[sid].get("SEX_MALE")
        about = [] if pd.isna(male) else ["homme" if male == 1 else "femme"]
        about += [] if pd.isna(age) else [f"{age:.0f} ans"]
        names[sid] = f"Patient n° {i}" + (f" ({', '.join(about)})" if about else "")
    return names


def read_auc(name: str) -> dict[str, float]:
    """First AUC of each row of a result table in ``docs/results``."""
    path = RESULTS / f"{name}.md"
    out: dict[str, float] = {}
    if path.exists():
        for key, value in re.findall(r"^\| ([^|]+?) \| (\d\.\d+)", path.read_text(encoding="utf-8"), flags=re.M):
            out.setdefault(key, float(value))
    return out


@st.cache_resource(show_spinner="Préparation du modèle (environ 30 secondes la première fois)…")
def get_bundle(config: str | None, overrides: tuple[str, ...]) -> core.DemoBundle:
    return core.load_or_train(load_config(config, list(overrides)))


def score_chart(score: float, threshold: float) -> alt.LayerChart:
    """Position of the score on a 0-100 scale, with the limit between low and high risk."""
    value, limit = points(score), points(threshold)
    x = alt.X("v:Q", scale=alt.Scale(domain=[0, 100]), axis=None)
    height, mid = 74, 44
    track = alt.Chart(pd.DataFrame({"v": [100]})).mark_bar(size=20, color="#e8ecf1", cornerRadius=4).encode(x=x, y=alt.value(mid))
    bar = alt.Chart(pd.DataFrame({"v": [value]})).mark_bar(size=20, color=ORANGE if score >= threshold else BLUE, cornerRadius=4).encode(
        x=x, y=alt.value(mid), tooltip=[alt.Tooltip("v:Q", title="Note sur 100")])
    line = pd.DataFrame({"v": [limit], "t": [f"limite : {limit}"]})
    rule = alt.Chart(line).mark_rule(color=INK, strokeWidth=2).encode(x=x, y=alt.value(mid - 16), y2=alt.value(mid + 16))
    label = alt.Chart(line).mark_text(color=INK, fontSize=14).encode(x=x, y=alt.value(14), text="t:N")
    ends = pd.DataFrame({"v": [0, 100], "t": ["0", "100"], "a": ["left", "right"]})
    marks = [alt.Chart(ends[ends["a"] == a]).mark_text(align=a, color=MUTED, fontSize=13).encode(x=x, y=alt.value(height - 4), text="t:N")
             for a in ("left", "right")]
    return alt.layer(track, bar, rule, label, *marks).properties(height=height)


def effect_chart(effects: pd.DataFrame) -> alt.LayerChart:
    d = effects.assign(name=effects["modality"].map(EXAMS), pts=(100 * effects["effect"]).round().astype(int))
    d["sens"] = ["Fait monter la note" if e >= 0 else "Fait baisser la note" for e in d["effect"]]
    d["label"] = [f"{p:+d}".replace("-", "−") if p else "0" for p in d["pts"]]
    lim = max(10, int(d["pts"].abs().max() * 1.3))
    x = alt.X("pts:Q", scale=alt.Scale(domain=[-lim, lim]), axis=None)
    y = alt.Y("name:N", sort=None, axis=alt.Axis(title=None, labelFontSize=14, labelLimit=220, domain=False, ticks=False))
    base = alt.Chart(d)
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        x=x, y=y,
        color=alt.Color("sens:N", scale=alt.Scale(domain=["Fait monter la note", "Fait baisser la note"], range=[ORANGE, BLUE]),
                        legend=alt.Legend(title=None, orient="top", labelFontSize=13)),
        tooltip=[alt.Tooltip("name:N", title="Examen"), alt.Tooltip("pts:Q", title="Points")])
    right = base.transform_filter("datum.pts >= 0").mark_text(align="left", dx=6, color=INK, fontSize=14).encode(x=x, y=y, text="label:N")
    left = base.transform_filter("datum.pts < 0").mark_text(align="right", dx=-6, color=INK, fontSize=14).encode(x=x, y=y, text="label:N")
    zero = alt.Chart(pd.DataFrame({"pts": [0]})).mark_rule(color=GREY).encode(x=x)
    return (zero + bars + right + left).properties(height=38 * len(d) + 45)


def bar_chart(rows: list[tuple[str, float, bool]], start: int, unit: str = "") -> alt.LayerChart:
    """Horizontal bars (name, value out of 100, highlighted?) with the value written at the end."""
    d = pd.DataFrame(rows, columns=["name", "v", "hi"])
    d["label"] = [f"{v:.0f}{unit}" for v in d["v"]]
    x = alt.X("v:Q", scale=alt.Scale(domain=[start, 110]), axis=None)
    y = alt.Y("name:N", sort=None, axis=alt.Axis(title=None, labelFontSize=14, labelLimit=330, domain=False, ticks=False))
    bars = alt.Chart(d.assign(start=start)).mark_bar(size=20, cornerRadiusEnd=4).encode(
        x=x, x2="start:Q", y=y, color=alt.condition("datum.hi", alt.value(BLUE), alt.value(GREY)),
        tooltip=[alt.Tooltip("name:N", title=" "), alt.Tooltip("v:Q", title="Valeur", format=".1f")])
    text = alt.Chart(d).mark_text(align="left", dx=6, color=INK, fontSize=14).encode(x=x, y=y, text="label:N")
    return (bars + text).properties(height=40 * len(d) + 10)


def tab_patient(b: core.DemoBundle) -> None:
    names = patient_names(b)
    left, right = st.columns([2, 3], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("1. Choisissez un patient", icon=":material/person:")
            sid = st.selectbox("Liste des patients", list(names), format_func=names.get, key="patient")
            info = b.patients.loc[sid]
            table = core.visit_table(b, sid)
            done = [m for m in b.layout.modalities if table.loc[b.layout.features[m]].notna().any(axis=None)]
            n = int(info["n_visits"])
            st.caption(f"A fait {n} visite{'s' if n > 1 else ''} en un an. Le modèle n'a jamais vu ce patient.")
        with st.container(border=True):
            st.subheader("2. Choisissez les examens", icon=":material/checklist:")
            used = st.pills("Cliquez sur un examen pour l'enlever ou le remettre", done, default=done, selection_mode="multi",
                            format_func=EXAMS.get, key=f"exams_{sid}", wrap=True)
            hidden = tuple(m for m in done if m not in used)
            absent = [EXAMS[m] for m in b.layout.modalities if m not in done]
            if absent:
                st.caption(f"Pas dans son dossier : {', '.join(absent)}.")
            with st.expander("Que contient chaque examen ?", icon=":material/help:"):
                st.markdown("\n".join(f"- **{EXAMS[m]}** : {EXAM_HELP[m]}" for m in b.layout.modalities))

    score = core.predict_patient(b, sid, hidden)
    with right, st.container(border=True):
        st.subheader("3. Lisez le résultat", icon=":material/monitor_heart:")
        if score is None:
            st.warning("Choisissez au moins un examen : sans données, le modèle ne peut pas répondre.", icon=":material/warning:")
            return
        high = score >= b.threshold
        st.markdown("Risque de développer Alzheimer dans les 3 ans")
        c1, c2 = st.columns([2, 3], vertical_alignment="center")
        with c1:
            st.subheader(":orange[Risque élevé]" if high else ":blue[Risque faible]")
            st.markdown(f"Note : **{points(score)} sur 100**")
        c2.altair_chart(score_chart(score, b.threshold), width="stretch",
                        alt=f"Note de {points(score)} sur 100, limite à {points(b.threshold)}")
        if hidden:
            full = core.predict_patient(b, sid)
            flip = (full >= b.threshold) != high
            st.markdown(f"Avec tous ses examens, la note était de **{points(full)}**."
                        + (" Le résultat a changé !" if flip else " Le résultat reste le même."))
        st.caption("Au-dessus de la limite, le risque est jugé élevé. La note sert à classer les patients : ce n'est pas un pourcentage de chance.")

        if st.toggle("Voir ce qui est vraiment arrivé", key=f"reveal_{sid}"):
            real = bool(info["label"])
            fact = (f"Ce patient a développé la maladie {info['event_month'] - info['t0']:.0f} mois plus tard." if real
                    else "Ce patient n'a pas développé la maladie dans les 3 ans.")
            if real == high:
                st.success(fact, title="Le modèle a raison", icon=":material/check_circle:")
            else:
                st.error(fact, title="Le modèle se trompe", icon=":material/cancel:")

        effects = core.modality_effects(b, sid, hidden)
        if len(effects):
            with st.expander("Quels examens ont compté ?", icon=":material/bar_chart:"):
                top = effects.loc[effects["effect"].abs().idxmax()]
                st.markdown(f"Le plus important ici : sans **{WITHOUT[top['modality']]}**, la note passerait de "
                            f"**{points(score)}** à **{points(top['without'])}**.")
                st.altair_chart(effect_chart(effects), width="stretch", alt="Points que chaque examen ajoute ou retire à la note")
                st.caption("Cela décrit le calcul du modèle, pas la cause de la maladie.")

    with st.expander("Dossier complet du patient", icon=":material/folder_open:"):
        rows = [{"Examen": EXAMS[m], "Mesure": MEASURES.get(f, f),
                 **{f"Mois {c}": "–" if pd.isna(v) else f"{v:.4g}".replace(".", ",") for c, v in table.loc[f].items()}}
                for m in b.layout.modalities for f in b.layout.features[m]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Mesures du patient à chaque visite")
        st.caption("Un tiret veut dire « pas mesuré ». Les volumes du cerveau sont rapportés à la taille du crâne.")


def tab_data(b: core.DemoBundle) -> None:
    a, n = b.cohort.attrition, len(b.cohort.labels)
    with st.container(border=True):
        st.subheader("Quels patients garde-t-on ?", icon=":material/filter_alt:")
        cols = st.columns(4)
        cols[0].metric("Au départ", a["subjects in source"])
        cols[1].metric("Retirés : pas de trouble léger", a["excluded: not_in_population"])
        cols[2].metric("Retirés : suivi trop court", a["excluded: censored"])
        cols[3].metric("Patients gardés", n)
        st.markdown(f"Parmi les {n} patients gardés, **{b.cohort.n_pos} ont développé la maladie** et **{n - b.cohort.n_pos} sont restés stables**.")
        st.caption("Suivi trop court : on ne sait pas ce que le patient est devenu, donc on ne peut pas s'en servir.")
    with st.container(border=True):
        st.subheader("Quels examens ont-ils passés ?", icon=":material/lab_profile:")
        h = b.cohort.history
        rows = [(EXAMS[m], 100 * h[b.layout.features[m]].notna().any(axis=1).groupby(h["subject_id"]).any().mean(), False)
                for m in b.layout.modalities]
        st.altair_chart(bar_chart(rows, 0, " %"), width="stretch", alt="Part des patients ayant passé chaque examen")
        st.markdown("Certains examens manquent souvent. **Le modèle doit donc savoir répondre avec un dossier incomplet.**")


def tab_model(b: core.DemoBundle) -> None:
    with st.container(border=True):
        st.subheader("Comment le modèle réfléchit", icon=":material/account_tree:")
        steps = [
            ("1. Il lit chaque examen", "Un petit réseau par type d'examen résume les mesures.", "Encodeurs (MLP)"),
            ("2. Il les met ensemble", "Il combine les examens présents et ignore ceux qui manquent.", "Attention masquée"),
            ("3. Il suit les visites", "Il lit les visites dans l'ordre, avec le temps entre elles.", "GRU"),
            ("4. Il donne une note", "La note va de 0 à 100, puis elle est comparée à la limite.", "Couche de sortie"),
        ]
        for col, (title, text, tech) in zip(st.columns(4), steps, strict=True):
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{title}**")
                st.markdown(text)
                st.badge(tech, color="blue")
    with st.container(border=True):
        st.subheader("Comment il a appris", icon=":material/school:")
        cols = st.columns(3)
        cols[0].metric("Patients pour apprendre", b.n_train)
        cols[1].metric("Patients pour régler la limite", b.n_val)
        cols[2].metric("Patients pour le tester", len(b.patients))
        n_params = f"{sum(p.numel() for p in b.model.parameters()):,}".replace(",", " ")
        st.markdown("Les patients de test ne servent jamais à l'apprentissage, comme des questions d'examen gardées secrètes.")
        st.caption(f"Détails techniques : {n_params} paramètres, AUC de {b.metrics['auc']:.3f} sur ces patients de test.".replace("0.", "0,"))


def question(title: str, answer: str, color: str, chart: alt.LayerChart, alt_text: str, text: str) -> None:
    with st.container(border=True):
        st.subheader(title)
        st.badge(answer, color=color, icon=":material/check:" if color == "green" else ":material/remove:")
        st.altair_chart(chart, width="stretch", alt=alt_text)
        st.markdown(text)


def tab_results() -> None:
    rq1, rq2, rq3 = (read_auc(n) for n in ("rq1", "rq2", "rq3"))
    if not (rq1 and rq2 and rq3):
        st.warning("Les tableaux de docs/results sont introuvables.")
        return
    st.markdown("**Comment lire ces chiffres ?** On prend un patient qui devient malade et un patient stable. "
                "Sur 100 paires, combien de fois le modèle donne-t-il la note la plus haute au bon patient ? "
                "En répondant au hasard, on obtient 50 : c'est là que commencent les barres.")
    question("Plusieurs examens valent-ils mieux qu'un seul ?", "Oui", "green", bar_chart([
        ("IRM seule", 100 * rq1["uni:mri"], False), ("PET seul", 100 * rq1["uni:pet"], False),
        ("Tests de mémoire seuls", 100 * rq1["uni:cog"], False), ("Les cinq ensemble", 100 * rq1["multi:all"], True),
        ("Méthode simple (régression logistique)", 100 * rq1["baseline:logreg-all"], False)], 50),
        "Paires bien classées selon les examens utilisés",
        "Les examens se complètent. La méthode simple fait un peu mieux que notre réseau : c'est fréquent avec peu de patients.")
    question("Suivre le patient pendant un an aide-t-il ?", "Pas ici", "gray", bar_chart([
        ("Dernière visite seule", 100 * rq2["static:anchor-only"], False), ("Toutes les visites", 100 * rq2["long:gru"], True)], 50),
        "Paires bien classées avec une ou plusieurs visites",
        "Les deux résultats sont presque égaux. En un an, les mesures changent trop peu pour aider.")
    curve = pd.DataFrame([{"x": round(10 * i), "v": 100 * rq3["none" if i == 0 else f"random:{i / 10:.1f}"]} for i in range(8)])
    curve["label"] = [f"{v:.0f}" if x in (0, 40, 70) else "" for x, v in zip(curve["x"], curve["v"], strict=True)]
    base = alt.Chart(curve).encode(
        x=alt.X("x:Q", axis=alt.Axis(title="Part des examens cachés (%)", values=[0, 20, 40, 60], grid=False, labelFontSize=13, titleFontSize=13)),
        y=alt.Y("v:Q", scale=alt.Scale(domain=[50, 100]), axis=alt.Axis(title=None, values=[50, 75, 100], labelFontSize=13)),
        tooltip=[alt.Tooltip("x:Q", title="Examens cachés (%)"), alt.Tooltip("v:Q", title="Paires bien classées", format=".1f")])
    question("Le modèle tient-il quand des examens manquent ?", "Oui", "green",
             (base.mark_line(color=BLUE, strokeWidth=2) + base.mark_point(color=BLUE, filled=True, size=70, opacity=1)
              + base.mark_text(dy=-16, color=INK, fontSize=14).encode(text="label:N")).properties(height=240),
             "Paires bien classées selon la part des examens cachés",
             "La qualité baisse doucement, sans s'effondrer.")
    st.caption("Moyennes sur 15 modèles et 675 patients synthétiques. Chiffre technique : l'AUC, multipliée par 100. Détails dans docs/resultats.md.")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args, _ = parser.parse_known_args()

    st.set_page_config(page_title="Prédire Alzheimer", page_icon=":material/neurology:", layout="wide")
    st.title("Ce patient risque-t-il de développer Alzheimer ?")
    synthetic = load_config(args.config, args.overrides)["data"]["source"] == "synthetic"
    st.caption("Tous les patients ont déjà un trouble léger de la mémoire. "
               + ("Ils sont fictifs. " if synthetic else "") + "Projet de recherche, sans usage médical.")
    b = get_bundle(args.config, tuple(args.overrides))
    tabs = st.tabs([":material/person: Tester un patient", ":material/database: Les données",
                    ":material/account_tree: Le modèle", ":material/bar_chart: Les résultats"])
    with tabs[0]:
        tab_patient(b)
    with tabs[1]:
        tab_data(b)
    with tabs[2]:
        tab_model(b)
    with tabs[3]:
        tab_results()


if __name__ == "__main__":
    main()
