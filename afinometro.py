import streamlit as st
import librosa
import numpy as np
import plotly.graph_objects as go
import json
import os
from datetime import date

# ---------- CONFIGURAÇÃO DA PÁGINA ----------
st.set_page_config(page_title="Afinômetro", page_icon="🎵", layout="wide")

ARQUIVO_PROGRESSO = "progresso.json"

# ---------- FUNÇÕES DE PROGRESSO ----------
def carregar_progresso():
    if os.path.exists(ARQUIVO_PROGRESSO):
        with open(ARQUIVO_PROGRESSO, "r") as f:
            return json.load(f)
    return {"xp": 0, "nivel": 1, "sequencia": 0, "ultimo_treino": ""}

def salvar_progresso(progresso):
    with open(ARQUIVO_PROGRESSO, "w") as f:
        json.dump(progresso, f)

def registrar_treino(progresso, xp_ganho):
    hoje = str(date.today())
    ultimo = progresso.get("ultimo_treino", "")

    if ultimo != hoje:
        if ultimo:
            from datetime import datetime
            d_ultimo = datetime.strptime(ultimo, "%Y-%m-%d").date()
            if (date.today() - d_ultimo).days == 1:
                progresso["sequencia"] += 1
            else:
                progresso["sequencia"] = 1
        else:
            progresso["sequencia"] = 1
        progresso["ultimo_treino"] = hoje

    progresso["xp"] += xp_ganho
    while progresso["xp"] >= progresso["nivel"] * 100:
        progresso["xp"] -= progresso["nivel"] * 100
        progresso["nivel"] += 1

    salvar_progresso(progresso)
    return progresso

# ---------- FUNÇÕES DE ÁUDIO ----------
def detectar_pitch(y, sr):
    """Detecta a frequência fundamental predominante (Hz)."""
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    freqs = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:
            freqs.append(pitch)
    if len(freqs) > 0:
        return float(np.median(freqs))
    return 0.0

def freq_para_nota(freq):
    """Converte frequência (Hz) para nome da nota musical."""
    if freq <= 0:
        return "—", 0
    notas = ["C", "C#", "D", "D#", "E", "F",
             "F#", "G", "G#", "A", "A#", "B"]
    A4 = 440.0
    n = round(12 * np.log2(freq / A4)) + 57
    nome = notas[n % 12]
    oitava = n // 12
    return f"{nome}{oitava}", n

# ---------- ESTADO INICIAL ----------
if "progresso" not in st.session_state:
    st.session_state.progresso = carregar_progresso()

progresso = st.session_state.progresso

# ---------- CABEÇALHO ----------
st.caption("Faça upload do **playback** e da **sua voz** para analisar tempo e afinação.")
st.title("🎵 Afinômetro")

# ---------- PAINEL DE GAMIFICAÇÃO ----------
col_a, col_b, col_c = st.columns(3)
col_a.metric("⭐ Nível", progresso["nivel"])
col_b.metric("🔥 Sequência", f"{progresso['sequencia']} dias")
col_c.metric("✨ XP Total", progresso["xp"])

xp_necessario = progresso["nivel"] * 100
st.write(f"{progresso['xp']}/{xp_necessario} XP para o próximo nível")
st.progress(progresso["xp"] / xp_necessario)
st.divider()

# ---------- ABAS ----------
aba1, aba2 = st.tabs(["🎼 Comparar Áudios", "🎤 Treino em Tempo Real"])

# ==================================================
# ABA 1: COMPARAR ÁUDIOS
# ==================================================
with aba1:
    st.subheader("Compare sua voz com a melodia original")
    col1, col2, col3 = st.columns(3)
    with col1:
        original_file = st.file_uploader("🎯 Música original (com voz)", type=["mp3", "wav"])
    with col2:
        playback_file = st.file_uploader("🎹 Playback (sem voz)", type=["mp3", "wav"])
    with col3:
        voz_file = st.file_uploader("🎤 Sua voz", type=["mp3", "wav"])

    if original_file and playback_file and voz_file:
        st.success("Os 3 arquivos foram recebidos! Analisando...")
        y_orig, sr_orig = librosa.load(original_file)
        y_play, sr_play = librosa.load(playback_file)
        y_voz, sr_voz = librosa.load(voz_file)

        tempo_orig, _ = librosa.beat.beat_track(y=y_orig, sr=sr_orig)
        tempo_play, _ = librosa.beat.beat_track(y=y_play, sr=sr_play)
        tempo_voz, _ = librosa.beat.beat_track(y=y_voz, sr=sr_voz)
        c1, c2, c3 = st.columns(3)
        c1.metric("BPM Original", f"{float(tempo_orig):.1f}")
        c2.metric("BPM Playback", f"{float(tempo_play):.1f}")
        c3.metric("BPM Voz", f"{float(tempo_voz):.1f}")

        freq_orig = detectar_pitch(y_orig, sr_orig)
        freq_voz = detectar_pitch(y_voz, sr_voz)
        nota_orig, _ = freq_para_nota(freq_orig)
        nota_voz, _ = freq_para_nota(freq_voz)

        if freq_orig > 0 and freq_voz > 0:
            diff_cents = 1200 * np.log2(freq_voz / freq_orig)
            st.markdown("### 🎯 Comparação de afinação (Sua voz × Original)")
            ca, cb = st.columns(2)
            ca.metric("🎵 Nota Original", nota_orig)
            cb.metric("🎤 Sua Nota", nota_voz, f"{diff_cents:+.0f} cents")

            if abs(diff_cents) <= 15:
                st.success("🎯 Muito afinada em relação à original!")
            elif abs(diff_cents) <= 40:
                st.warning("😊 Perto! Pequeno desvio da melodia original.")
            else:
                st.error("🎧 Bastante fora da melodia original, vale treinar mais.")

        onsets = librosa.onset.onset_detect(y=y_voz, sr=sr_voz, units="time")
        if len(onsets) > 0:
            st.info(f"⏱️ Sua voz começa em: **{onsets[0]:.2f} segundos**")

        fig = go.Figure()
        t_orig = np.linspace(0, len(y_orig) / sr_orig, len(y_orig))
        t_play = np.linspace(0, len(y_play) / sr_play, len(y_play))
        t_voz = np.linspace(0, len(y_voz) / sr_voz, len(y_voz))
        fig.add_trace(go.Scatter(x=t_orig, y=y_orig, name="Original", opacity=0.5))
        fig.add_trace(go.Scatter(x=t_play, y=y_play, name="Playback", opacity=0.5))
        fig.add_trace(go.Scatter(x=t_voz, y=y_voz, name="Sua Voz", opacity=0.5))
        fig.update_layout(title="Comparação das Ondas Sonoras",
                          xaxis_title="Tempo (segundos)", yaxis_title="Amplitude")
        st.plotly_chart(fig, use_container_width=True)

        if st.button("✅ Concluir análise (+20 XP)", key="xp_aba1"):
            st.session_state.progresso = registrar_treino(st.session_state.progresso, 20)
            st.balloons()
            st.rerun()

# ==================================================
# ABA 2: TREINO COM TECLADO DE REFERÊNCIA
# ==================================================
with aba2:
    st.subheader("🎹 Treino com Nota de Referência")
    st.write("Selecione uma nota, ouça a referência e **sustente por 5 segundos** cantando afinado.")

    NOMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    def nome_para_freq(nome, oitava):
        A4 = 440.0
        idx = NOMES.index(nome)
        n = idx + (oitava + 1) * 12  # MIDI
        return A4 * (2 ** ((n - 69) / 12))

    # ---------- Sequência C3 -> C6 ----------
    NOTAS_FREQ = {}
    sequencia_notas = []
    for oit in range(3, 7):
        for nome in NOMES:
            if oit == 6 and NOMES.index(nome) > NOMES.index("C"):
                continue
            chave = f"{nome}{oit}"
            NOTAS_FREQ[chave] = nome_para_freq(nome, oit)
            sequencia_notas.append(chave)

    # ---------- ESTADO ----------
    if "idx_nota" not in st.session_state:
        st.session_state.idx_nota = sequencia_notas.index("C3")
    # controla se o XP desta nota já foi contabilizado
    if "xp_contabilizado" not in st.session_state:
        st.session_state.xp_contabilizado = False

    st.session_state.idx_nota = max(0, min(st.session_state.idx_nota,
                                           len(sequencia_notas) - 1))
    nota_alvo = sequencia_notas[st.session_state.idx_nota]
    freq_alvo = NOTAS_FREQ[nota_alvo]

    def avancar_nota():
        """Vai para a próxima nota e reseta o controle de XP."""
        if st.session_state.idx_nota < len(sequencia_notas) - 1:
            st.session_state.idx_nota += 1
        st.session_state.xp_contabilizado = False

    # ---------- SOM DE PIANO (5s, sustentado) ----------
    import io
    from scipy.io import wavfile

    def gerar_tom_piano(freq, dur=5.0, sr=44100):
        t = np.linspace(0, dur, int(sr * dur), False)
        harmonicos = [(1, 1.0), (2, 0.5), (3, 0.28), (4, 0.16),
                      (5, 0.09), (6, 0.05)]
        onda = np.zeros_like(t)
        for mult, amp in harmonicos:
            onda += amp * np.sin(2 * np.pi * freq * mult * t)
        onda /= np.max(np.abs(onda))
        env = np.ones_like(t)
        atk = int(0.005 * sr)
        env[:atk] = np.linspace(0, 1, atk)
        env *= np.exp(-0.6 * t)
        onda *= env
        onda = 0.5 * onda / np.max(np.abs(onda))
        buf = io.BytesIO()
        wavfile.write(buf, sr, (onda * 32767).astype(np.int16))
        return buf.getvalue()

    # ---------- SELETOR DE NOTA (mobile-friendly) ----------
    st.markdown("#### 🎵 Escolha a nota")

    col_prev, col_meio, col_next = st.columns([1, 2, 1])
    with col_prev:
        if st.button("◀ Descer", use_container_width=True,
                     disabled=st.session_state.idx_nota == 0):
            st.session_state.idx_nota -= 1
            st.session_state.xp_contabilizado = False
            st.rerun()
    with col_meio:
        st.markdown(
            f"<h2 style='text-align:center;margin:0;color:#2e7d32'>{nota_alvo}</h2>"
            f"<p style='text-align:center;margin:0;color:gray'>{freq_alvo:.1f} Hz</p>",
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button("Subir ▶", use_container_width=True,
                     disabled=st.session_state.idx_nota == len(sequencia_notas) - 1):
            st.session_state.idx_nota += 1
            st.session_state.xp_contabilizado = False
            st.rerun()

    # Dropdown alternativo (bom para pular direto pra uma nota específica)
    nova_nota = st.selectbox("Ou pule direto para uma nota:", sequencia_notas,
                             index=st.session_state.idx_nota)
    if nova_nota != nota_alvo:
        st.session_state.idx_nota = sequencia_notas.index(nova_nota)
        st.session_state.xp_contabilizado = False
        st.rerun()

    st.markdown(f"🔊 **Ouça a nota {nota_alvo}:**")
    st.audio(gerar_tom_piano(freq_alvo), format="audio/wav")

    st.divider()
    st.markdown("#### 🎤 Agora grave você sustentando a nota por 5s")
    audio_gravado = st.audio_input("Clique para gravar")

    def freq_para_nome(freq):
        if freq <= 0:
            return "—"
        n = round(12 * np.log2(freq / 440.0)) + 69
        return f"{NOMES[n % 12]}{n // 12 - 1}"

    if audio_gravado is not None:
        y_rt, sr_rt = librosa.load(audio_gravado)
        duracao = len(y_rt) / sr_rt

        f0 = librosa.yin(y_rt, fmin=80, fmax=1200, sr=sr_rt)
        tempos = librosa.times_like(f0, sr=sr_rt)

        # ---------- MARGEM DE 5% ----------
        margem_percent = 0.05
        tolerancia_cents = 1200 * np.log2(1 + margem_percent)  # ~84.5 cents
        limite_sup = freq_alvo * (1 + margem_percent)
        limite_inf = freq_alvo * (1 - margem_percent)

        # ---------- FILTRO: descarta erros de detecção (oitava/ruído) ----------
        faixa_valida = (f0 > freq_alvo * 0.5) & (f0 < freq_alvo * 2.0)
        f0_cantadas = f0[faixa_valida]

        acertos = 0
        desvios = []
        for f in f0_cantadas:
            cents = 1200 * np.log2(f / freq_alvo)
            desvios.append(cents)
            if limite_inf <= f <= limite_sup:
                acertos += 1

        n_validos = len(f0_cantadas)
        tempo_afinado = (acertos / n_validos) * duracao if n_validos > 0 else 0

        freq_media = float(np.median(f0_cantadas)) if n_validos > 0 else 0
        nota_cantada = freq_para_nome(freq_media)
        cents_medio = np.median(desvios) if desvios else 0
        estabilidade = np.std(desvios) if desvios else 0

        st.markdown("### 🎤 O que você cantou")
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("🎯 Nota alvo", nota_alvo)
        cc2.metric("🎙️ Sua nota", nota_cantada, f"{cents_medio:+.0f} cents")

        if abs(cents_medio) <= tolerancia_cents:
            cc3.metric("Ajuste", "✅ No alvo!")
            st.success(f"🎯 Perfeito! Você está cantando **{nota_cantada}**, dentro da margem de 5%.")
        elif cents_medio < 0:
            cc3.metric("Ajuste", "⬆️ Suba")
            st.warning(f"⬆️ Você está **abaixo** ({cents_medio:.0f} cents). "
                       f"Precisa **subir** um pouco a voz para chegar em {nota_alvo}.")
        else:
            cc3.metric("Ajuste", "⬇️ Desça")
            st.warning(f"⬇️ Você está **acima** (+{cents_medio:.0f} cents). "
                       f"Precisa **descer** um pouco a voz para chegar em {nota_alvo}.")

        st.markdown("### 📊 Resultado")
        c1, c2, c3 = st.columns(3)
        c1.metric("⏱️ Duração", f"{duracao:.1f}s")
        c2.metric("✅ Tempo afinado", f"{tempo_afinado:.1f}s")
        c3.metric("📐 Estabilidade", f"±{estabilidade:.0f} cents",
                  help="Menor = voz mais firme, sem oscilar")

        # ---------- GRÁFICO (esconde erros de detecção) ----------
        f0_plot = np.where(faixa_valida, f0, np.nan)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tempos, y=f0_plot, name="Sua voz (Hz)",
                                 line=dict(color="royalblue"), connectgaps=False))
        fig.add_hline(y=freq_alvo, line_dash="dash", line_color="green",
                      annotation_text=f"Alvo {nota_alvo}")
        fig.add_hrect(y0=limite_inf, y1=limite_sup,
                      fillcolor="green", opacity=0.15, line_width=0)
        fig.update_layout(title="🎯 Sua nota × Nota alvo (faixa verde = margem 5%)",
                          xaxis_title="Tempo (s)", yaxis_title="Frequência (Hz)",
                          yaxis_range=[freq_alvo * 0.6, freq_alvo * 1.6])
        st.plotly_chart(fig, use_container_width=True)

        # ==================================================
        # VALIDAÇÃO AUTOMÁTICA (5s) — sem trapaça
        # ==================================================
        if tempo_afinado >= 5:
            # XP contabilizado AUTOMATICAMENTE e só UMA vez por nota
            if not st.session_state.xp_contabilizado:
                st.session_state.progresso = registrar_treino(
                    st.session_state.progresso, 30)
                st.session_state.xp_contabilizado = True
                st.balloons()

            st.success(
                f"🏆 Parabéns! Você sustentou **{nota_alvo}** por {tempo_afinado:.1f}s "
                f"e ganhou **+30 XP**! Pronto para a próxima?"
            )

            if st.session_state.idx_nota < len(sequencia_notas) - 1:
                if st.button("✅ Pronto! Ir para a próxima nota",
                             use_container_width=True, key="pronto_prox"):
                    avancar_nota()
                    st.rerun()
            else:
                st.info("🎉 Você chegou ao topo (C6)! Parabéns pela jornada completa!")

        elif tempo_afinado >= 3:
            faltou = 5 - tempo_afinado
            st.warning(
                f"😊 Quase lá! Você segurou por {tempo_afinado:.1f}s — "
                f"faltaram só **{faltou:.1f}s** para completar a nota {nota_alvo}."
            )
            colr1, colr2 = st.columns(2)
            with colr1:
                if st.button("🔁 Tentar novamente", use_container_width=True,
                             key="retry_1"):
                    st.rerun()
            with colr2:
                if st.button("✖ Sair / trocar nota", use_container_width=True,
                             key="sair_1"):
                    st.rerun()

        else:
            st.error(
                f"🎧 Ops! Você ficou afinado apenas {tempo_afinado:.1f}s. "
                f"Respire fundo e tente sustentar a nota {nota_alvo} com mais firmeza!"
            )
            colr3, colr4 = st.columns(2)
            with colr3:
                if st.button("🔁 Tentar novamente", use_container_width=True,
                             key="retry_2"):
                    st.rerun()
            with colr4:
                if st.button("✖ Sair / trocar nota", use_container_width=True,
                             key="sair_2"):
                    st.rerun()
