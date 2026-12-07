# feat(attention/sampling): Arquitetura "Transformer Transmental" — Modulação Dinâmica de Gravidade, Entropia Espectral e Regimes de Atenção

Este Pull Request apresenta a proposta conceitual, a simulação espectral e de amostragem em Python e a integração com a camada de atenção em C (`girotron_attention.h` / `girotron_llm_service.c` / `run.c`) para o conceito de **Transformer Transmental**.

O conceito de **Transformer Transmental** trata o modelo como um sistema de estados mutáveis que alterna entre foco e contenção ("ancorado") e abertura e associação livre ("expandido") conforme um sinal espectral normalizado entre `0.0` e `1.0` modulando a camada de gravidade (`girotron_gravity`) e a temperatura de geração. Na prática técnica, continua sendo cálculo sobre tensores e probabilidades, mas funciona como uma arquitetura reativa e criativa capaz de responder de forma mais direta ou mais dispersa conforme a dinâmica espectral do ambiente (como contrastes dinâmicos de um concerto ou densidade e altas frequências).

Na arquitetura proposta, o modelo não mantém uma temperatura ou um comportamento de atenção fixo durante toda a geração: em vez disso, ele lê sinais espectrais do ambiente — como a entropia espectral de Shannon via FFT e espectrograma e a fração de energia em frequências mais altas — para compor um pulso normalizado entre `0.0` e `1.0` que modula uma gravidade efetiva (`girotron_gravity`) e a temperatura aplicada aos *logits*. Quando a gravidade efetiva se aproxima de `1.0`, o sistema opera em um regime mais ancorado e concentrado, puxando a distribuição para caminhos de maior peso e menor dispersão; quando a gravidade cede em resposta a maior dispersão espectral ou energia nas bandas superiores, a temperatura sobe e o regime transita para um estado mais expansivo, explorando alternativas menos óbvias na distribuição de probabilidades.

No lado da inferência em C (`-std=gnu99`), o cabeçalho `girotron_attention.h` mantém compatibilidade direta com o caminho padrão quando `girotron_gravity` está em `1.0f` e aplica o ajuste baseado na entropia da atenção quando `girotron_gravity < 0.999f`, enquanto `girotron_llm_service.c` define a variável global e atualiza seu valor a partir de um arquivo escrito atomicamente pelo processo em Python, permitindo testar tanto a simulação isolada quanto a execução lado a lado no `run.c` compilado com `-lm` sob o mesmo *prompt* e *seed*.

Para validar, execute `python3 transmental_transformer.py` para observar a transição entre os regimes e a publicação em `/tmp/girotron_gravity.txt`, e compile o binário em C com `gcc -O2 -std=gnu99 run.c girotron_llm_service.c -lm -o run_girotron` comparando as saídas com gravidade fixa em `1.0f` e com modulação dinâmica ativa, ficando a captura de áudio ao vivo via microfone como evolução seguinte.

--- PYTHON: transmental_transformer.py ---

import os
import time
import numpy as np
from scipy.signal import spectrogram
from scipy.special import softmax
from scipy.stats import entropy

GRAVITY_PATH = "/tmp/girotron_gravity.txt"


def medir_pulso_espectral(sinal: np.ndarray, fs: int = 48000, f_corte: float = 4000.0) -> dict:
    sinal = np.asarray(sinal, dtype=np.float64)
    if sinal.size < 8:
        return {"entropia_espectral": 0.0, "razao_alta_freq": 0.0, "pulso": 0.0}

    janela = np.hanning(len(sinal))
    potencia = np.abs(np.fft.rfft(sinal * janela)) ** 2
    freqs = np.fft.rfftfreq(len(sinal), d=1.0 / fs)

    total = float(np.sum(potencia)) + 1e-12
    alta = float(np.sum(potencia[freqs >= f_corte]))
    razao_alta = float(np.clip(alta / total, 0.0, 1.0))

    nperseg = min(256, len(sinal))
    _, _, Sxx = spectrogram(sinal, fs=fs, nperseg=nperseg)
    energia_bandas = np.sum(Sxx, axis=1)
    prob_bandas = energia_bandas / (np.sum(energia_bandas) + 1e-12)
    h_bits = float(entropy(prob_bandas, base=2))
    h_max = float(np.log2(max(len(prob_bandas), 2)))
    entropia_norm = float(np.clip(h_bits / h_max, 0.0, 1.0))

    pulso = float(np.clip(0.6 * entropia_norm + 0.4 * razao_alta, 0.0, 1.0))
    return {
        "entropia_espectral": entropia_norm,
        "razao_alta_freq": razao_alta,
        "pulso": pulso,
    }


def calcular_estado_transmental(pulso_sinal: float, gravity_base: float = 0.8) -> dict:
    s = float(np.clip(pulso_sinal, 0.0, 1.0))
    gravity_efetiva = float(np.clip(gravity_base - 0.65 * s + 0.25 * (1.0 - s), 0.1, 1.0))
    temperatura = float(0.25 + 1.45 * (1.0 - gravity_efetiva))

    if gravity_efetiva >= 0.72:
        modo = "Ancorado (foco e clareza)"
    elif gravity_efetiva >= 0.42:
        modo = "Limiar (tensão e ponte simbólica)"
    else:
        modo = "Expandido (associação livre e abstração)"

    return {
        "gravity": round(gravity_efetiva, 4),
        "temperatura": round(temperatura, 4),
        "modo": modo,
    }


def amostrar_token_transmental(logits: np.ndarray, temperatura: float) -> tuple[int, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    t = max(float(temperatura), 1e-4)
    logits_estaveis = (logits - np.max(logits)) / t
    probs = softmax(logits_estaveis)
    token_id = int(np.random.choice(len(probs), p=probs))
    return token_id, probs


def publicar_gravity_c(valor: float, caminho: str = GRAVITY_PATH) -> None:
    tmp_path = f"{caminho}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"{float(np.clip(valor, 0.0, 1.0)):.6f}\n")
    os.replace(tmp_path, caminho)


if __name__ == "__main__":
    fs = 48000
    t = np.linspace(0, 0.1, int(fs * 0.1), endpoint=False)
    candidatos = ["limiar", "eco", "estrutura", "horizonte", "silêncio", "espelho"]
    logits_base = np.array([2.2, 1.9, 1.7, 1.3, 1.1, 0.8])

    cenarios = {
        "Ambiente Seco / Tonal": np.sin(2 * np.pi * 440.0 * t),
        "Concerto / Ressonância": (
            0.6 * np.sin(2 * np.pi * 523.25 * t)
            + 0.3 * np.sin(2 * np.pi * 4400.0 * t)
            + np.random.normal(0, 0.12, len(t))
        ),
        "Alta Energia Espectral": (
            0.4 * np.sin(2 * np.pi * 8200.0 * t)
            + np.random.normal(0, 0.45, len(t))
        ),
    }

    for nome, sinal in cenarios.items():
        leitura = medir_pulso_espectral(sinal, fs=fs)
        estado = calcular_estado_transmental(leitura["pulso"])
        idx, probs = amostrar_token_transmental(logits_base, estado["temperatura"])
        publicar_gravity_c(estado["gravity"])
        print(
            f"[{nome}] pulso={leitura['pulso']:.3f} | "
            f"gravity={estado['gravity']:.3f} | temp={estado['temperatura']:.3f} | "
            f"modo='{estado['modo']}' | token='{candidatos[idx]}' ({probs[idx]:.2f})"
        )
        time.sleep(0.05)

--- C: girotron_llm_service.c ---

#include <stdio.h>
#include <stdlib.h>

float girotron_gravity = 1.0f;

static float girotron_clamp01(float v) {
    if (v < 0.0f) return 0.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

void girotron_atualizar_gravity_de_arquivo(const char *caminho) {
    FILE *f = fopen(caminho, "r");
    if (!f) return;

    float novo_valor = 1.0f;
    if (fscanf(f, "%f", &novo_valor) == 1) {
        girotron_gravity = girotron_clamp01(novo_valor);
    }
    fclose(f);
}

/* Exemplo de chamada no loop de atenção em run.c (após #include "girotron_attention.h"):
 * girotron_atualizar_gravity_de_arquivo("/tmp/girotron_gravity.txt");
 * girotron_attention_forward(q, k_cache, v_cache, att, xb, pos, head_size, p->kv_dim);
 */
