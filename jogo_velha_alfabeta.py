"""
╔══════════════════════════════════════════════════════════════╗
║   JOGO DA VELHA — GRADE CONFIGURÁVEL                        ║
║   Minimax com Poda Alfa-Beta + Heurística para grades > 3×3 ║
╚══════════════════════════════════════════════════════════════╝

Suporte a grades de 3×3 até 5×5 (ou maior).
Para grades maiores que 3×3, o minimax usa:
  - Limite de profundidade (MAX_DEPTH)
  - Função heurística que avalia sequências parciais
  - Poda alfa-beta para reduzir nós avaliados

Requisitos: ipywidgets, IPython
Instale com: pip install ipywidgets
"""

import math
import time
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

# ──────────────────────────────────────────────────────────────
#  CONFIGURAÇÃO INICIAL (altere aqui antes de rodar)
# ──────────────────────────────────────────────────────────────

N          = 5   # Tamanho do tabuleiro (N x N). Recomendado: 3, 4 ou 5.
WIN        = 4   # Quantas peças em linha para vencer. Deve ser <= N.
MAX_DEPTH  = 3   # Profundidade máxima do minimax. Valores altos = IA mais lenta.

# ──────────────────────────────────────────────────────────────
#  CONSTANTES
# ──────────────────────────────────────────────────────────────

JOGADOR_X = 'X'   # Humano
JOGADOR_O = 'O'   # IA
VAZIO     = ' '


# ──────────────────────────────────────────────────────────────
#  LÓGICA DO JOGO
# ──────────────────────────────────────────────────────────────

def inicializar_tabuleiro(n=N):
    return [[VAZIO] * n for _ in range(n)]


def verificar_vencedor(tabuleiro, jogador, n=None, win=None):
    """
    Retorna as células da linha vencedora se `jogador` venceu, ou None.
    Verifica linhas, colunas e diagonais com comprimento >= WIN.
    """
    n   = n   or len(tabuleiro)
    win = win or WIN
    direcoes = [(0, 1), (1, 0), (1, 1), (1, -1)]

    for r in range(n):
        for c in range(n):
            if tabuleiro[r][c] != jogador:
                continue
            for dr, dc in direcoes:
                linha = [(r, c)]
                for k in range(1, win):
                    nr, nc = r + dr * k, c + dc * k
                    if 0 <= nr < n and 0 <= nc < n and tabuleiro[nr][nc] == jogador:
                        linha.append((nr, nc))
                    else:
                        break
                if len(linha) == win:
                    return linha
    return None


def tabuleiro_cheio(tabuleiro):
    return all(tabuleiro[i][j] != VAZIO
               for i in range(len(tabuleiro))
               for j in range(len(tabuleiro[0])))


def obter_movimentos_validos(tabuleiro):
    n = len(tabuleiro)
    return [(i, j) for i in range(n) for j in range(n) if tabuleiro[i][j] == VAZIO]


# ──────────────────────────────────────────────────────────────
#  HEURÍSTICA (usada quando profundidade limite é atingida)
# ──────────────────────────────────────────────────────────────

def heuristica(tabuleiro, n=None, win=None):
    """
    Avalia o tabuleiro sem busca exaustiva.
    Percorre todas as janelas de comprimento WIN em cada direção
    e pontua sequências parciais de O (positivo) e X (negativo).
    """
    n   = n   or len(tabuleiro)
    win = win or WIN
    score = 0
    direcoes = [(0, 1), (1, 0), (1, 1), (1, -1)]

    def pontuar_janela(celulas, jogador):
        """Pontua uma janela de WIN células para um jogador."""
        count = celulas.count(jogador)
        vazios = celulas.count(VAZIO)
        inimigo = JOGADOR_X if jogador == JOGADOR_O else JOGADOR_O
        if celulas.count(inimigo) > 0:
            return 0
        if count == win:
            return 100_000
        if count == win - 1 and vazios >= 1:
            return 1_000
        if count == win - 2 and vazios >= 2:
            return 10
        return count

    for r in range(n):
        for c in range(n):
            for dr, dc in direcoes:
                janela = []
                for k in range(win):
                    nr, nc = r + dr * k, c + dc * k
                    if 0 <= nr < n and 0 <= nc < n:
                        janela.append(tabuleiro[nr][nc])
                if len(janela) == win:
                    score += pontuar_janela(janela, JOGADOR_O)
                    score -= pontuar_janela(janela, JOGADOR_X)

    return score


# ──────────────────────────────────────────────────────────────
#  MINIMAX COM PODA ALFA-BETA
# ──────────────────────────────────────────────────────────────

_stats = {"nos": 0, "podas": 0}


def minimax(tabuleiro, profundidade, alpha, beta, is_maximizando, n=None, win=None):
    """
    Minimax com poda alfa-beta e limite de profundidade.

    Parâmetros
    ----------
    tabuleiro       : estado atual do jogo
    profundidade    : profundidade restante (diminui a cada nível)
    alpha           : melhor valor garantido para o maximizador
    beta            : melhor valor garantido para o minimizador
    is_maximizando  : True se é a vez do maximizador (JOGADOR_O / IA)
    n               : tamanho do tabuleiro
    win             : comprimento da linha vencedora

    Retorna
    -------
    float: avaliação do estado
    """
    _stats["nos"] += 1
    n   = n   or len(tabuleiro)
    win = win or WIN

    # Verificação de vitória — bônus/penalidade pelo depth (prefere vitórias rápidas)
    if verificar_vencedor(tabuleiro, JOGADOR_O, n, win):
        return 100_000 + profundidade
    if verificar_vencedor(tabuleiro, JOGADOR_X, n, win):
        return -100_000 - profundidade
    if tabuleiro_cheio(tabuleiro):
        return 0

    # Limite de profundidade → heurística
    if profundidade == 0:
        return heuristica(tabuleiro, n, win)

    movimentos = obter_movimentos_validos(tabuleiro)

    if is_maximizando:
        melhor = -math.inf
        for linha, coluna in movimentos:
            tabuleiro[linha][coluna] = JOGADOR_O
            escore = minimax(tabuleiro, profundidade - 1, alpha, beta, False, n, win)
            tabuleiro[linha][coluna] = VAZIO
            melhor = max(melhor, escore)
            alpha = max(alpha, melhor)
            if beta <= alpha:
                _stats["podas"] += 1
                break
        return melhor
    else:
        melhor = math.inf
        for linha, coluna in movimentos:
            tabuleiro[linha][coluna] = JOGADOR_X
            escore = minimax(tabuleiro, profundidade - 1, alpha, beta, True, n, win)
            tabuleiro[linha][coluna] = VAZIO
            melhor = min(melhor, escore)
            beta = min(beta, melhor)
            if beta <= alpha:
                _stats["podas"] += 1
                break
        return melhor


def encontrar_melhor_jogada(tabuleiro, n=None, win=None, max_depth=None):
    """
    Encontra a melhor jogada para a IA usando minimax com poda alfa-beta.

    Retorna
    -------
    (linha, coluna) da melhor jogada, ou None se não há movimentos.
    """
    n         = n         or len(tabuleiro)
    win       = win       or WIN
    max_depth = max_depth or MAX_DEPTH

    _stats["nos"] = 0
    _stats["podas"] = 0

    melhor_escore = -math.inf
    melhor_jogada = None

    for linha, coluna in obter_movimentos_validos(tabuleiro):
        tabuleiro[linha][coluna] = JOGADOR_O
        escore = minimax(tabuleiro, max_depth, -math.inf, math.inf, False, n, win)
        tabuleiro[linha][coluna] = VAZIO
        if escore > melhor_escore:
            melhor_escore = escore
            melhor_jogada = (linha, coluna)

    return melhor_jogada


# ──────────────────────────────────────────────────────────────
#  INTERFACE — IPYWIDGETS
# ──────────────────────────────────────────────────────────────

# Estado global
tabuleiro = inicializar_tabuleiro()
game_over = False
score_x = score_o = score_draw = 0

# Controles de configuração
size_dropdown = widgets.Dropdown(
    options=[('3 × 3', 3), ('4 × 4', 4), ('5 × 5', 5)],
    value=N,
    description='Grade:',
    style={'description_width': '60px'},
    layout=widgets.Layout(width='150px')
)
win_dropdown = widgets.Dropdown(
    options=[('3 em linha', 3), ('4 em linha', 4), ('5 em linha', 5)],
    value=WIN,
    description='Vitória:',
    style={'description_width': '60px'},
    layout=widgets.Layout(width='160px')
)
depth_dropdown = widgets.Dropdown(
    options=[('Prof. 2', 2), ('Prof. 3', 3), ('Prof. 4', 4), ('Prof. 5', 5)],
    value=MAX_DEPTH,
    description='IA:',
    style={'description_width': '40px'},
    layout=widgets.Layout(width='140px')
)
reset_button = widgets.Button(
    description='Novo jogo',
    button_style='primary',
    icon='refresh',
    layout=widgets.Layout(width='120px')
)

status_label = widgets.HTML(
    value="<p style='margin:0;font-size:14px'>Sua vez — você joga com <b>X</b></p>"
)
stats_label = widgets.HTML(value="")
output_area = widgets.Output()
board_output = widgets.Output()


def cell_button(i, j, n):
    """Cria um botão de célula com tamanho proporcional ao grid."""
    sz = max(60, min(90, 300 // n))
    fs = max(20, sz // 2)
    return widgets.Button(
        description=VAZIO,
        layout=widgets.Layout(width=f'{sz}px', height=f'{sz}px',
                              font_size=f'{fs}px', font_weight='bold',
                              border='1px solid lightgray')
    )


grid_buttons = []


def build_grid(n):
    """Reconstrói a grade de botões."""
    global grid_buttons
    grid_buttons = [[cell_button(i, j, n) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(n):
            grid_buttons[i][j].on_click(on_button_clicked)
    sz = max(60, min(90, 300 // n))
    cols = ' '.join([f'{sz}px'] * n)
    return widgets.GridBox(
        [b for row in grid_buttons for b in row],
        layout=widgets.Layout(grid_template_columns=cols, grid_gap='0px 0px')
    )


def update_stats(nos=None, podas=None, tempo_ms=None,
                 sx=None, so=None, sd=None):
    """Atualiza o painel de estatísticas."""
    def fmt(v):
        return f'{v:,}'.replace(',', '.') if isinstance(v, int) else v

    parts = []
    if nos is not None:
        parts.append(f'<b>{fmt(nos)}</b> nós avaliados')
    if podas is not None:
        parts.append(f'<b>{fmt(podas)}</b> podas')
    if tempo_ms is not None:
        parts.append(f'<b>{tempo_ms:.0f} ms</b> (IA)')
    placar = f' &nbsp;|&nbsp; X: <b>{sx}</b> &nbsp; O: <b>{so}</b> &nbsp; Empates: <b>{sd}</b>'
    stats_label.value = (
        "<p style='font-size:12px;color:#666;margin:4px 0'>"
        + ' &nbsp;·&nbsp; '.join(parts) + placar + "</p>"
    )


def disable_board():
    for row in grid_buttons:
        for b in row:
            b.disabled = True


def check_game_status(n, win):
    """Verifica vitória/empate e atualiza UI. Retorna True se o jogo acabou."""
    global game_over, score_x, score_o, score_draw

    venc_x = verificar_vencedor(tabuleiro, JOGADOR_X, n, win)
    venc_o = verificar_vencedor(tabuleiro, JOGADOR_O, n, win)

    if venc_x:
        status_label.value = "<p style='font-size:14px;color:#185FA5'><b>Você venceu!</b> Parabéns.</p>"
        score_x += 1
        game_over = True
        disable_board()
        for r, c in venc_x:
            grid_buttons[r][c].button_style = 'success'
        return True
    if venc_o:
        status_label.value = "<p style='font-size:14px;color:#993556'><b>A IA venceu!</b></p>"
        score_o += 1
        game_over = True
        disable_board()
        for r, c in venc_o:
            grid_buttons[r][c].button_style = 'warning'
        return True
    if tabuleiro_cheio(tabuleiro):
        status_label.value = "<p style='font-size:14px'><b>Empate!</b></p>"
        score_draw += 1
        game_over = True
        disable_board()
        return True
    return False


def on_button_clicked(b):
    """Callback: jogada do humano → jogada da IA."""
    global tabuleiro, game_over
    if game_over:
        return

    n   = size_dropdown.value
    win = win_dropdown.value
    depth = depth_dropdown.value

    coords = None
    for i in range(n):
        for j in range(n):
            if grid_buttons[i][j] is b:
                coords = (i, j)
                break

    if not coords or tabuleiro[coords[0]][coords[1]] != VAZIO:
        return

    r, c = coords
    tabuleiro[r][c] = JOGADOR_X
    b.description = JOGADOR_X
    b.disabled = True
    b.button_style = 'info'

    if check_game_status(n, win):
        update_stats(sx=score_x, so=score_o, sd=score_draw)
        return

    status_label.value = "<p style='font-size:14px;color:#888'>IA pensando...</p>"

    t0 = time.perf_counter()
    ai_move = encontrar_melhor_jogada(tabuleiro, n=n, win=win, max_depth=depth)
    tempo_ms = (time.perf_counter() - t0) * 1000

    if ai_move:
        ar, ac = ai_move
        tabuleiro[ar][ac] = JOGADOR_O
        grid_buttons[ar][ac].description = JOGADOR_O
        grid_buttons[ar][ac].disabled = True
        grid_buttons[ar][ac].button_style = 'danger'

    update_stats(nos=_stats["nos"], podas=_stats["podas"],
                 tempo_ms=tempo_ms,
                 sx=score_x, so=score_o, sd=score_draw)

    if check_game_status(n, win):
        return

    status_label.value = "<p style='font-size:14px'>Sua vez — você joga com <b>X</b></p>"


grid_widget = [build_grid(N)]   # lista para mutação dentro do closure


def on_reset_clicked(_=None):
    """Reinicia o jogo com os parâmetros atuais."""
    global tabuleiro, game_over
    n   = size_dropdown.value
    win = win_dropdown.value

    tabuleiro = inicializar_tabuleiro(n)
    game_over = False

    new_grid = build_grid(n)
    grid_widget[0] = new_grid

    status_label.value = "<p style='font-size:14px'>Sua vez — você joga com <b>X</b></p>"
    stats_label.value = ""
    output_area.clear_output()

    with board_output:
        clear_output(wait=True)
        display(new_grid)


def on_size_change(_):
    """Ao mudar o tamanho, ajusta as opções de vitória e reinicia."""
    n = size_dropdown.value
    win_dropdown.options = [(f'{k} em linha', k) for k in range(3, n + 1)]
    win_dropdown.value = min(win_dropdown.value, n)
    on_reset_clicked()


# Conecta callbacks
reset_button.on_click(on_reset_clicked)
size_dropdown.observe(on_size_change, names='value')
win_dropdown.observe(lambda _: on_reset_clicked(), names='value')
depth_dropdown.observe(lambda _: on_reset_clicked(), names='value')

# ──────────────────────────────────────────────────────────────
#  MONTAR E EXIBIR A UI
# ──────────────────────────────────────────────────────────────

controls = widgets.HBox(
    [size_dropdown, win_dropdown, depth_dropdown, reset_button],
    layout=widgets.Layout(gap='12px', flex_wrap='wrap', align_items='center')
)

ui = widgets.VBox([
    widgets.HTML("<h3 style='margin-bottom:8px'>Jogo da Velha — Minimax com Poda Alfa-Beta</h3>"),
    controls,
    status_label,
    stats_label,
    board_output,
    output_area,
])

with board_output:
    display(grid_widget[0])

display(ui)
