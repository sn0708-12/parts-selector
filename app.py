import html
import io
import os
import urllib.parse
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="資材・部品 AI選定システム", page_icon="🏗️", layout="wide")

MODEL_ID = "gemini-3.5-flash-lite"

# 日本語フォントの設定（Streamlit Cloud上のIPAゴシック等を自動検出）
FONT_PATHS = [
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
]
JP_FONT_PROP = None
for fp in FONT_PATHS:
    if os.path.exists(fp):
        JP_FONT_PROP = fm.FontProperties(fname=fp)
        break
if JP_FONT_PROP is None:
    JP_FONT_PROP = fm.FontProperties(family="sans-serif")

# ==========================================
# 1. Pydantic スキーマ定義
# ==========================================
class MaterialRequirementsResponse(BaseModel):
    design_thought_process: str = Field(
        description="【最重要】部品をリストアップする前の設計思考メモ。電源種別、配線ルートごとの必要心数（2C/3C/4Cの使い分け）、制御シーケンス（自己保持の有無）、接続・固定・支持に必要な副資材（ボックス、コネクタ、端子、ボルト、サドル等）をプロの現場監督・設計士として論理的に整理すること。"
    )
    project_summary: str = Field(description="工事概要の簡潔な要約")
    requirements: list[MaterialRequirement] = Field(description="上記の設計思考メモに基づいて抽出した必要部材のリスト")

    item_name: str = Field(description="必要な部材・部品の名称")
    specification: str = Field(description="求められる仕様・規格・サイズ・材質・定格など")
    quantity: float = Field(description="必要数量（0より大きい数値のみ）")
    unit: str = Field(description="数量の単位（例：m、個、本、台、組、枚、セットなど）")
    notes: str = Field(default="", description="施工条件や選定上の注意点")

class MaterialRequirementsResponse(BaseModel):
    project_summary: str = Field(description="工事概要の簡潔な要約")
    requirements: list[MaterialRequirement] = Field(description="抽出した必要部材のリスト")

class PricedMaterial(BaseModel):
    item_name: str = Field(description="部材名称")
    specification: str = Field(description="選定製品の仕様・規格")
    manufacturer: str = Field(description="実在するメーカー名")
    model_number: str = Field(description="実在する型式・品番")
    order_code: str = Field(description="モノタロウやミスミ等の注文コード（確実な場合のみ記載。不明時は '型式検索で確認' と記載）")
    reference_site: str = Field(description="主な参照通販サイト名（例：ミスミ、モノタロウ）")
    unit_price: int = Field(description="1単位あたりの市場参考単価（日本円・0以上の整数・税抜実勢価格）")
    quantity: float = Field(description="数量（入力された数量をそのまま維持）")
    unit: str = Field(description="単位（入力された単位をそのまま維持）")
    price_basis: str = Field(description="単価の根拠・備考")

class PricedMaterialListResponse(BaseModel):
    items: list[PricedMaterial] = Field(description="実在メーカー・型式・単価を調査した部材リスト")

class ElecNode(BaseModel):
    node_id: str = Field(description="部品の一意ID（例：N1, N2...）")
    label: str = Field(description="部品名・端子記号（例：既設電源 AC100V、3路SW①(0-1-3)、LED照明① など）")
    node_type: str = Field(description="'power'（電源・ブレーカー）、'switch'（スイッチ・ボタン・リレー接点）、'load'（照明・モーター・コイル・表示灯）、'joint'（ジョイントボックス・端子台）のいずれか")
    x: int = Field(description="図面上の横位置（10〜90の整数。左が電源、中央がスイッチ・制御、右が負荷機器）")
    y: int = Field(description="図面上の縦位置（15〜85の整数。上から下へ順番に配置）")

class ElecWire(BaseModel):
    from_id: str = Field(description="接続元の node_id")
    to_id: str = Field(description="接続先の node_id")
    cable_label: str = Field(description="ケーブル種別・心数・距離・色（例：VVF1.6-2C (5m) 黒・白、VVF1.6-3C 渡り(黒・白・赤) など）")
    is_3core_or_control: bool = Field(default=False, description="3心ケーブルや制御・渡り線の場合は True、通常の2心・主回路は False")

class DrawingSpec(BaseModel):
    drawing_type: str = Field(description="'frame'（アルミフレーム・架台・安全柵）、'drilling'（穴あけ・プレート加工・アンカー固定）、'electrical'（電気配線・複線結線・制御シーケンス）のいずれか1つ")
    title: str = Field(description="図面の表題")
    width_mm: int = Field(default=1000, description="全体幅 W (mm)")
    depth_mm: int = Field(default=600, description="全体奥行 D (mm)")
    height_mm: int = Field(default=1200, description="全体高さ H (mm)")
    hole_pitch_x_mm: int = Field(default=400, description="穴あけ加工時の横ピッチ (mm)")
    hole_pitch_y_mm: int = Field(default=300, description="穴あけ加工時の縦ピッチ (mm)")
    hole_spec: str = Field(default="4-φ14 貫通穴 / M12アンカー", description="穴径・タップ・アンカー仕様の注記")
    elec_nodes: list[ElecNode] = Field(default=[], description="電気工事の場合の機器・スイッチ・照明等の配置リスト")
    elec_wires: list[ElecWire] = Field(default=[], description="電気工事の場合の機器間の配線・ケーブル種別・距離のリスト")
    main_components: list[str] = Field(description="図中に記載する主要構成要素・機器のリスト（最大6項目）")
    wiring_or_assembly_notes: list[str] = Field(description="施工・組立・結線上の重要ポイント（最大5項目）")


# ==========================================
# 2. セキュリティ（合言葉認証）とAPIクライアント準備
# ==========================================
def check_password() -> bool:
    app_password = st.secrets.get("APP_PASSWORD", "")
    if not app_password:
        return True
    if st.session_state.get("authenticated", False):
        return True

    st.title("🔒 資材・部品 AI選定システム（認証）")
    st.info("関係者専用ツールです。共有された「合言葉（パスワード）」を入力してください。")
    pwd = st.text_input("合言葉（パスワード）", type="password")
    if st.button("ログイン", type="primary"):
        if pwd == app_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("合言葉が違います。もう一度確認してください。")
    return False

def get_genai_client() -> genai.Client:
    api_key = st.secrets.get("GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        st.error("設定エラー：Secrets に 'GEMINI_API_KEY' が登録されていません。")
        st.stop()
    return genai.Client(api_key=api_key.strip())
# ==========================================
# 3. AI選定ロジック（2段階JSON＋図面仕様抽出）
# ==========================================
def run_selection_ai(memo_text: str, category: str):
    client = get_genai_client()

    if category == "機械工事":
        domain_instruction = """
        【機械工事（アルミフレーム・架台・穴あけ・組立）の積算厳守ルール】
        1. アルミフレーム・構造物（安全柵・架台・カバー等）の場合：
           - フレーム本体（30×30、40×40、40×80等の定尺またはカット品）だけでなく、結合に必要な**「ブラケット（L字金具）、後入れナット（Tナット）、六角穴付ボルト、エンドキャップ」**を結合箇所の数から逆算して漏れなく計上すること。
           - パネル（ポリカーボネート板・アルミ複合板等）がある場合は、パネル固定用の**「パネルホルダー・溝ゴム・扉用ヒンジ・取っ手・マグネットキャッチ」**も計上すること。
           - 床面据付や移動用として、**「アジャスターフット・キャスター・ベースプレート・アンカーボルト」**を必要に応じて計上すること。
        2. 穴あけ・タップ加工・機器据付の場合：
           - アンカーボルトや固定ボルトのサイズに応じた**「下穴用ドリルキリ（コンクリート用/鉄工用）、タップ（M6/M8/M10/M12等）、座金（平ワッシャー・スプリングワッシャー）、防振ゴム・ライナー（レベル調整用シム）」**などの副資材・消耗工具も漏れなくリストアップすること。
        """
    elif category == "電気工事":
        domain_instruction = """
        【電気工事・制御盤シーケンス設計の厳守ルール】
        部品をリストアップする際、実際に制御盤を製作する電気設計士として以下の回路構成を展開し、**色・接点・相数ごとに必ず行を分けて**計上してください。

        1. 運転・停止シーケンスの条件分岐（入力内容に応じて回路を切り替えること）：
           - **【パターンA：通常の運転・停止（起動ボタン・停止ボタンがある場合）】**
             - モーメンタリボタンで運転を維持するため、**「自己保持回路」**を構成し、**起動用押しボタン（1a・緑）**、**停止用押しボタン（1b・赤）**、**自己保持・運転指令用電磁リレー＋ソケット（例：オムロン MY2N + PYFZ-08）**をそれぞれ別明細で計上すること。
           - **【パターンB：寸動運転（「押している間だけ運転」「インチング」等の指示がある場合）】**
             - 自己保持は**不要（除外）**とし、停止用押しボタンも除外すること。**寸動用押しボタン（1a・緑など）**から直接インバーターの運転端子へ指令を送るシンプルな回路構成にすること（他の制御用途がない限り自己保持リレーは計上しないこと）。
           - **表示灯の回路連動**：電源表示灯（白または赤）、運転表示灯（緑・リレー接点またはインバーターRUN出力連動）、必要に応じて異常表示灯（橙・インバーター異常出力連動）をそれぞれ別の行で計上すること。
           - **制御回路保護**：制御電源用にサーキットプロテクタ（CP）または2P1Eブレーカーを計上すること。

        2. 盤内制御配線（KIV）の色別・サイズ別分離：
           - 色ごとに必ず別の行（別明細）として出力すること（「黄色・緑色まとめて1式」は禁止）。
           - AC制御回路用：**KIV 1.25sq 黄色**
           - DC制御回路がある場合：**KIV 1.25sq 青色**
           - アース（接地）用：**KIV 緑色**（主回路容量に適合したサイズ：45kWなら14sq〜22sq等）

        3. 大容量主回路のダブル配線（並列配線）の条数計算：
           - モーター・インバーター容量が30kW以上（45kW等）の大電流回路では、盤内主回路配線（一次側MCCB〜インバーター〜二次側端子台）に太物単線1本ではなく、**許容電流を満たすサイズの単芯ケーブル（KIVまたはCV単芯）を「2本並列（ダブル配線）× 3相（R・S・T / U・V・W）」**で選定し、実長（例：1相あたり片道2m × 3相 × 2本並列 ＝ 12m など）を具体的に計算して数量に反映すること。
           - また、いかなる場合でも配線を選定する際は許容電流値を厳守して選定してください。
        """
    else:
        domain_instruction = """
        【電気・機械 複合工事の積算重要ポイント】
        - 機械側のアルミフレーム・架台・穴あけ・アンカー・副資材と、電気側の電源・制御回路（自己保持の有無・KIV色分け）の両方を体系立てて漏れなく抽出してください。
        """

    step1_prompt = f"""
       【設計思考の鉄則（モグラ叩き防止）】
       - いきなり部品を並べず、必ず最初に `design_thought_process` で「どうやって電気・動力を繋ぐか（配線ルートと2C/3C等の必要心数）」「どうやって固定・結線するか（ボックス・コネクタ・端子・ボルトナット・支持材）」を物理法則と工事の常識から逆算して言語化してください。
       - 「本体機器やスイッチだけでは絶対に現場施工が完了しない」という前提に立ち、設計思考メモで挙げた副資材・消耗品を1つも漏らさず `requirements` に計上してください。
       - あなたは熟練の「{category}」の設計・積算担当者です。
       - 以下の工事概要メモを分析し、施工に必要となる資材・部品のリスト、要求仕様、必要な数量および単位を漏れなく抽出してください。

{domain_instruction}

【共通ルール】
- 数量（quantity）は必ず正の数値で出力してください。
- 単位（unit）は市場で流通・積算される一般的な単位（m, 本, 個, 台, 組, 枚, 箱, セット など）にしてください。
- 長さや数量が概算指定の場合は、必要に応じて余裕分（ロス）を見込んだ理由を notes に記載してください。

【工事概要メモ】
{memo_text}
"""
    res_step1 = client.models.generate_content(
        model=MODEL_ID,
        contents=step1_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=MaterialRequirementsResponse,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        ),
    )
    requirements_data: MaterialRequirementsResponse = res_step1.parsed
    requirements_json = requirements_data.model_dump_json(indent=2)

    step2_prompt = f"""
あなたは建設資材・電材・FA機械要素部品（ミスミ・SUS等）の調達スペシャリストです。
以下のStep 1で抽出された必要部材リスト（JSON）の各項目について、日本国内で広く流通している「実在のメーカー名」「実在の型式（品番）」「通販サイトの注文コード」「一般的な市場参考単価（1単位あたりの円単価）」を選定・算出してください。

【メーカー選定の目安】
- 機械・アルミフレーム・FA部材：ミスミ（MISUMI）、SUS、SMC、CKD、THK、鍋屋バイテック（NBK）、サンコーテクノ、ユニカ など
- 電気・制御部材：パナソニック、未来工業、富士電線工業、日東工業、オムロン、三菱電機、富士電機 など

【重要なルール】
1. 架空のメーカーや型式は絶対に出力せず、定番の実在製品を選定してください。
2. order_code（注文コード）は、モノタロウやミスミ等の注文コードが確実に分かる場合のみ記載してください。少しでも曖昧・不確実な場合は、デタラメな数字を作らず必ず「型式検索で確認」と記載してください。
3. reference_site（参照サイト）は、その部材の調達・価格参照に適したサイト名（「ミスミ」「モノタロウ」など）を記載してください。
4. unit_price（単価）は「1単位（unit）あたりの価格（日本円・整数）」に換算し、根拠を price_basis に明記してください。
5. 入力JSONの quantity（数量）および unit（単位）は原則変更しないでください。

【必要部材リスト（JSON）】
{requirements_json}
"""
    res_step2 = client.models.generate_content(
        model=MODEL_ID,
        contents=step2_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=PricedMaterialListResponse,
            thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        ),
    )
    priced_data: PricedMaterialListResponse = res_step2.parsed

    step3_prompt = f"""
あなたは第一種電気工事士および機械設計士です。以下の工事概要メモと選定部材をもとに、A4図面シートに描画するための正確な作図データをJSONで作成してください。

【図面タイプ別の作図ルール】
1. 電気工事・配線工事の場合（drawing_type = 'electrical'）：
   - 現場の機器配置と実際の電気結線（複線図・シーケンス図）を再現するため、`elec_nodes` と `elec_wires` を必ず作成してください。
   - **配置座標 (x, y)**：電源（既設電源・ブレーカー）を左側（x=15〜20）、ジョイントボックスやスイッチ・リレーを中央（x=45〜55）、照明器具やモーターなどの負荷を右側（x=80〜85）に配置し、重ならないように縦位置（y=20〜80）をずらしてください。
   - **3路スイッチ回路の場合**：電源(L/N) → ジョイントボックス → 3路スイッチ①(0-1-3) と 3路スイッチ②(0-1-3) 間の「VVF 1.6-3C（黒・白・赤の渡り線）」 → 照明器具への送り配線（VVF 1.6-2C）と距離（m）が正確に追えるように結線してください。
   - **インバーター・制御盤の場合**：一次側MCCB → インバーター → モーターの主回路（ダブル配線時はその旨記載）と、起動PB(1a)・停止PB(1b)・自己保持リレー(MY2N)・表示灯の制御結線を表現してください。
2. アルミフレーム・安全柵・架台の場合（drawing_type = 'frame'）：
   - 幅(width_mm)・奥行(depth_mm)・高さ(height_mm)を抽出してください。
3. 穴あけ加工・ベースプレート・アンカー固定の場合（drawing_type = 'drilling'）：
   - 幅・奥行と穴ピッチ(hole_pitch_x_mm, hole_pitch_y_mm)・穴仕様(hole_spec)を抽出してください。

【工事概要メモ】
{memo_text}
"""

    res_step3 = client.models.generate_content(
        model=MODEL_ID,
        contents=step3_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DrawingSpec,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        ),
    )
    drawing_data: DrawingSpec = res_step3.parsed
    return requirements_data, priced_data, drawing_data
# ==========================================
# 4. A4図面描画エンジン（PDF＆画像生成）
# ==========================================
def generate_drawing_bytes(spec: DrawingSpec, category: str):
    fig = plt.figure(figsize=(11.69, 8.27), dpi=150)
    ax_frame = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax_frame.set_xlim(0, 100)
    ax_frame.set_ylim(0, 100)
    ax_frame.axis("off")

    ax_frame.add_patch(patches.Rectangle((1, 1), 98, 98, fill=False, lw=2, edgecolor="#222"))
    ax_frame.add_patch(patches.Rectangle((55, 1), 44, 14, fill=False, lw=1.5, edgecolor="#222"))
    ax_frame.plot([55, 99], [8, 8], color="#222", lw=1)
    ax_frame.plot([72, 72], [1, 15], color="#222", lw=1)

    ax_frame.text(56.5, 11.2, f"工事区分: {category}", fontproperties=JP_FONT_PROP, fontsize=9)
    ax_frame.text(73.5, 11.2, "単位: mm (概略寸法)", fontproperties=JP_FONT_PROP, fontsize=9)
    ax_frame.text(56.5, 4.2, f"図名: {spec.title[:22]}", fontproperties=JP_FONT_PROP, fontsize=10, fontweight="bold")
    ax_frame.text(73.5, 4.2, "AI自動作図システム", fontproperties=JP_FONT_PROP, fontsize=9)

    ax_draw = fig.add_axes([0.06, 0.12, 0.50, 0.80])
    ax_draw.set_aspect("equal")
    ax_draw.axis("off")

    if spec.drawing_type == "frame":
        w, h = max(spec.width_mm, 200), max(spec.height_mm, 200)
        scale = 60.0 / max(w, h)
        rw, rh = w * scale, h * scale
        ox, oy = 20, 22

        beam = max(1.8, min(rw, rh) * 0.05)
        ax_draw.add_patch(patches.Rectangle((ox, oy), beam, rh, facecolor="#d0d7de", edgecolor="#222", lw=1.2))
        ax_draw.add_patch(patches.Rectangle((ox + rw - beam, oy), beam, rh, facecolor="#d0d7de", edgecolor="#222", lw=1.2))
        ax_draw.add_patch(patches.Rectangle((ox, oy + rh - beam), rw, beam, facecolor="#d0d7de", edgecolor="#222", lw=1.2))
        ax_draw.add_patch(patches.Rectangle((ox, oy + beam * 1.5), rw, beam, facecolor="#d0d7de", edgecolor="#222", lw=1.2))
        ax_draw.add_patch(patches.Rectangle((ox, oy + rh * 0.5), rw, beam * 0.8, facecolor="#e6ebf1", edgecolor="#444", lw=1))
        ax_draw.add_patch(patches.Rectangle((ox + beam, oy + beam * 2.5), rw - beam * 2, rh - beam * 3.5, facecolor="#f0f7ff", alpha=0.5, edgecolor="#0969da", ls="--", lw=0.8))

        ax_draw.annotate("", xy=(ox, oy - 6), xytext=(ox + rw, oy - 6), arrowprops=dict(arrowstyle="<->", color="#d1242f", lw=1.2))
        ax_draw.text(ox + rw / 2, oy - 10, f"W = {w} mm", fontproperties=JP_FONT_PROP, fontsize=10, color="#d1242f", ha="center")
        ax_draw.annotate("", xy=(ox - 6, oy), xytext=(ox - 6, oy + rh), arrowprops=dict(arrowstyle="<->", color="#d1242f", lw=1.2))
        ax_draw.text(ox - 10, oy + rh / 2, f"H = {h} mm", fontproperties=JP_FONT_PROP, fontsize=10, color="#d1242f", va="center", rotation=90)
        ax_draw.text(ox + rw / 2, oy + rh + 5, f"【正面概略図】参考奥行 D = {spec.depth_mm} mm", fontproperties=JP_FONT_PROP, fontsize=11, ha="center", fontweight="bold")
        ax_draw.set_xlim(0, 100)
        ax_draw.set_ylim(0, 100)

    elif spec.drawing_type == "drilling":
        w, d = max(spec.width_mm, 100), max(spec.depth_mm, 100)
        scale = 58.0 / max(w, d)
        rw, rd = w * scale, d * scale
        ox, oy = 22, 24

        ax_draw.add_patch(patches.Rectangle((ox, oy), rw, rd, facecolor="#f6f8fa", edgecolor="#222", lw=1.5))
        px = min(spec.hole_pitch_x_mm * scale, rw * 0.8)
        py = min(spec.hole_pitch_y_mm * scale, rd * 0.8)
        hx1, hx2 = ox + (rw - px) / 2, ox + (rw + px) / 2
        hy1, hy2 = oy + (rd - py) / 2, oy + (rd + py) / 2

        for hx in [hx1, hx2]:
            for hy in [hy1, hy2]:
                ax_draw.add_patch(patches.Circle((hx, hy), radius=2.0, facecolor="#fff", edgecolor="#d1242f", lw=1.5))
                ax_draw.plot([hx - 3, hx + 3], [hy, hy], color="#666", lw=0.6, ls="-.")
                ax_draw.plot([hx, hx], [hy - 3, hy + 3], color="#666", lw=0.6, ls="-.")

        ax_draw.annotate("", xy=(hx1, hy1 - 5), xytext=(hx2, hy1 - 5), arrowprops=dict(arrowstyle="<->", color="#0969da", lw=1.1))
        ax_draw.text((hx1 + hx2) / 2, hy1 - 9, f"穴ピッチ X = {spec.hole_pitch_x_mm}", fontproperties=JP_FONT_PROP, fontsize=9, color="#0969da", ha="center")
        ax_draw.annotate("", xy=(hx2 + 5, hy1), xytext=(hx2 + 5, hy2), arrowprops=dict(arrowstyle="<->", color="#0969da", lw=1.1))
        ax_draw.text(hx2 + 8, (hy1 + hy2) / 2, f"Y = {spec.hole_pitch_y_mm}", fontproperties=JP_FONT_PROP, fontsize=9, color="#0969da", va="center", rotation=90)

        ax_draw.annotate("", xy=(ox, oy - 11), xytext=(ox + rw, oy - 11), arrowprops=dict(arrowstyle="<->", color="#222", lw=1.1))
        ax_draw.text(ox + rw / 2, oy - 15, f"外形幅 W = {w} mm", fontproperties=JP_FONT_PROP, fontsize=9.5, ha="center")
        ax_draw.text(ox + rw / 2, oy + rd + 5, f"【平面・穴あけ加工図】{spec.hole_spec}", fontproperties=JP_FONT_PROP, fontsize=10.5, ha="center", fontweight="bold")
        ax_draw.set_xlim(0, 100)
        ax_draw.set_ylim(0, 100)

    else:
        # 電気工事：JIS電気用図記号による複線接続図（R・S・T 3相母線／単相2線式対応）
        ax_draw.set_xlim(0, 100)
        ax_draw.set_ylim(0, 100)
        ax_draw.text(50, 97, f"【複線接続図】{spec.title[:24]}", fontproperties=JP_FONT_PROP, fontsize=11, ha="center", fontweight="bold")

        # 上部：電源母線（R・S・T）の描画
        bus_y = [91, 88, 85]
        bus_labels = ["R", "S", "T"]
        for by, bl in zip(bus_y, bus_labels):
            ax_draw.plot([6, 94], [by, by], color="#111", lw=1.3)
            ax_draw.text(4, by, bl, fontproperties=JP_FONT_PROP, fontsize=9, fontweight="bold", ha="right", va="center")

        # 系統（分岐回路）の抽出（最大3系統まで並べて描画）
        branches = spec.main_components[:3] if spec.main_components else ["動力回路 1", "動力回路 2"]
        num_b = len(branches)
        x_centers = [24, 54, 82][:num_b]

        for idx, (xc, comp_name) in enumerate(zip(x_centers, branches), start=1):
            xs = [xc - 3.5, xc, xc + 3.5]  # U, V, W の3相縦ライン

            # 1. 母線からの分岐点（黒丸）とMCCB（配線用遮断器）
            for x_line, by in zip(xs, bus_y):
                ax_draw.plot(x_line, by, "ko", markersize=3.5)
                ax_draw.plot([x_line, x_line], [by, 77], color="#111", lw=1.1)
                # MCCB 接点シンボル（×印＋斜め開離線）
                ax_draw.plot(x_line, 77, "kx", markersize=5)
                ax_draw.plot([x_line - 1.5, x_line], [72, 77], color="#111", lw=1.1)
                ax_draw.plot([x_line, x_line], [72, 62], color="#111", lw=1.1)

            # MCCB 連動破線と名称
            ax_draw.plot([xs[0] - 0.8, xs[2]], [74.5, 74.5], color="#111", lw=0.8, ls="--")
            ax_draw.text(xs[2] + 2, 75, f"MCCB0{idx}\n3P", fontproperties=JP_FONT_PROP, fontsize=7.5, va="center")

            # 2. 電流計（A）シンボル（S相に挿入）
            ax_draw.add_patch(patches.Circle((xs[1], 58), radius=3.2, facecolor="#fff", edgecolor="#111", lw=1.2, zorder=3))
            ax_draw.text(xs[1], 58, "A", fontproperties=JP_FONT_PROP, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=4)
            ax_draw.text(xs[0] - 2, 58, f"A0{idx}", fontproperties=JP_FONT_PROP, fontsize=7.5, ha="right", va="center")

            for x_line in xs:
                ax_draw.plot([x_line, x_line], [62, 48], color="#111", lw=1.1)

            # 3. 電磁接触器（MC）接点シンボル
            for x_line in xs:
                ax_draw.plot([x_line - 1.5, x_line], [44, 48], color="#111", lw=1.1)
                ax_draw.plot([x_line, x_line], [44, 38], color="#111", lw=1.1)
            ax_draw.plot([xs[0] - 0.8, xs[2]], [46, 46], color="#111", lw=0.8, ls="--")
            ax_draw.text(xs[2] + 2, 46, f"MC0{idx}", fontproperties=JP_FONT_PROP, fontsize=7.5, va="center")

            # 4. サーマルリレー（THR）シンボル（長方形枠＋バイメタル凹凸）
            ax_draw.add_patch(patches.Rectangle((xs[0] - 2, 31), 11, 6, fill=False, edgecolor="#111", lw=1.0, ls="--"))
            for x_line in xs:
                ax_draw.plot([x_line, x_line], [38, 35], color="#111", lw=1.1)
                ax_draw.plot([x_line, x_line - 1.2, x_line - 1.2, x_line], [35, 35, 33, 33], color="#111", lw=1.1)
                ax_draw.plot([x_line, x_line], [33, 21], color="#111", lw=1.1)
            ax_draw.text(xs[2] + 2, 34, f"THR0{idx}", fontproperties=JP_FONT_PROP, fontsize=7.5, va="center")

            # 5. 盤境界線（一点鎖線）
            ax_draw.plot([6, 94], [25, 25], color="#333", lw=0.9, ls="-.")

            # 6. モーター（M）シンボル＋アース（E）記号
            motor_y = 14
            ax_draw.add_patch(patches.Circle((xc, motor_y), radius=5.0, facecolor="#fff", edgecolor="#111", lw=1.4, zorder=3))
            ax_draw.text(xc, motor_y, "M", fontproperties=JP_FONT_PROP, fontsize=11, fontweight="bold", ha="center", va="center", zorder=4)
            # 3相線のモーター接続（扇形）
            ax_draw.plot([xs[0], xc - 2.5], [21, motor_y + 4.2], color="#111", lw=1.1)
            ax_draw.plot([xs[1], xc], [21, motor_y + 5.0], color="#111", lw=1.1)
            ax_draw.plot([xs[2], xc + 2.5], [21, motor_y + 4.2], color="#111", lw=1.1)

            # アース線（E）と接地シンボル
            ex = xs[2] + 3.5
            ax_draw.plot([ex, ex, xc + 4.5], [28, motor_y + 1.5, motor_y + 1.5], color="#111", lw=1.0)
            ax_draw.plot([ex - 2, ex + 2], [28, 28], color="#111", lw=1.2)
            ax_draw.plot([ex - 1.3, ex + 1.3], [29, 29], color="#111", lw=1.0)
            ax_draw.plot([ex - 0.6, ex + 0.6], [30, 30], color="#111", lw=0.9)
            ax_draw.text(ex + 2.5, 28, "E", fontproperties=JP_FONT_PROP, fontsize=7.5, va="center")

            # 負荷名称ラベル（モーター下）
            short_lbl = comp_name[:12]
            ax_draw.text(xc, 5.5, short_lbl, fontproperties=JP_FONT_PROP, fontsize=8, ha="center", va="center", fontweight="bold")

    ax_note = fig.add_axes([0.58, 0.22, 0.38, 0.70])
    ax_note.set_xlim(0, 100)
    ax_note.set_ylim(0, 100)
    ax_note.axis("off")

    ax_note.text(0, 95, "■ 主要構成部材・仕様", fontproperties=JP_FONT_PROP, fontsize=11, fontweight="bold", color="#0969da")
    y_cursor = 88
    for comp in spec.main_components[:6]:
        ax_note.text(2, y_cursor, f"・{comp[:32]}", fontproperties=JP_FONT_PROP, fontsize=9.5)
        y_cursor -= 6.5

    y_cursor -= 4
    ax_note.text(0, y_cursor, "■ 施工・組立・結線上の注意点", fontproperties=JP_FONT_PROP, fontsize=11, fontweight="bold", color="#d1242f")
    y_cursor -= 7
    for note in spec.wiring_or_assembly_notes[:5]:
        ax_note.text(2, y_cursor, f"・{note[:32]}", fontproperties=JP_FONT_PROP, fontsize=9.5)
        y_cursor -= 6.5

    pdf_buf = io.BytesIO()
    png_buf = io.BytesIO()
    fig.savefig(pdf_buf, format="pdf")
    fig.savefig(png_buf, format="png")
    plt.close(fig)
    return pdf_buf.getvalue(), png_buf.getvalue()
# ==========================================
# 5. Webアプリ画面（UI：見積書＋図面PDF出力）
# ==========================================
def main():
    if not check_password():
        return

    st.title("🏗️ 資材・部品 AI選定 ＆ 概略図面生成システム")
    st.caption("工事概要を入力すると、必要部材・型式・注文コード・概算見積書と、A4概略図面（PDF）を自動生成します。")

    category = st.selectbox(
        "工事区分を選択",
        ["機械工事", "電気工事", "電気・機械 複合工事"],
    )

    memo_text = st.text_area(
        "工事概要・現場メモを入力（顧客名や社外秘情報は入れないでください）",
        value="",
        placeholder="例：工場内の搬送コンベア横に、40×40アルミフレームで安全柵（幅2000mm×奥行1000mm×高さ1800mm）を製作。ポリカ透明パネル（t3）をはめ込み、床にはM10アンカーで固定する。",
        height=140,
    )

    if st.button("AIで部品選定・見積・図面PDFを作成", type="primary"):
        if not memo_text.strip():
            st.warning("工事概要を入力してください。")
            return
            
        with st.spinner("AIが部材選定・単価調査を実行中です（約15〜20秒）..."):
            try:
                req_data, priced_data, drawing_data = run_selection_ai(memo_text.strip(), category)
                if category != "電気工事":
                    pdf_bytes, png_bytes = generate_drawing_bytes(drawing_data, category)
            except Exception as e:
                st.error(f"エラーが発生しました: {e}")
                return

        st.success("選定・概算見積もり・概略図面の作成が完了しました！")
        st.info(f"**工事概要の要約：** {req_data.project_summary}")
        with st.expander("🧠 AIの設計思考プロセス（配線ルート・心数・施工計画の根拠）を見る", expanded=True):
            st.write(req_data.design_thought_process)

        # 1. 概算見積書テーブルの表示
        st.subheader("📋 1. 資材・部品 概算見積書")
        table_rows = []
        total_amount = 0
        for idx, item in enumerate(priced_data.items, start=1):
            subtotal = round(item.unit_price * item.quantity)
            total_amount += subtotal
            qty_str = f"{item.quantity:g}"

            q_encoded = urllib.parse.quote(f"{item.manufacturer} {item.model_number}")
            model_encoded = urllib.parse.quote(item.model_number)
            m_host = ".".join(["www", "monotaro", "com"])
            monotaro_url = f"https://{m_host}/s/?c=&q={q_encoded}"

            s_host = ".".join(["jp", "misumi-ec", "com"])
            misumi_url = f"https://{s_host}/vona2/result/?Keyword={model_encoded}"

            table_rows.append({
                "No.": idx,
                "部材名": item.item_name,
                "仕様・規格": item.specification,
                "メーカー": item.manufacturer,
                "型式・品番": item.model_number,
                "注文コード": f"{item.order_code}（{item.reference_site}）",
                "モノタロウ検索": monotaro_url,
                "ミスミ検索": misumi_url,
                "数量": qty_str,
                "単位": item.unit,
                "市場単価": f"¥{item.unit_price:,}",
                "小計": f"¥{subtotal:,}",
                "単価根拠": item.price_basis,
            })

        st.dataframe(
            table_rows,
            column_config={
                "モノタロウ検索": st.column_config.LinkColumn("モノタロウ", display_text="🔍検索"),
                "ミスミ検索": st.column_config.LinkColumn("ミスミ", display_text="🔍検索"),
            },
            hide_index=True,
            use_container_width=True,
        )
        st.metric(label="合計金額（市場参考価格ベース・税抜）", value=f"¥{total_amount:,}")

                # 2. 概略図面プレビュー＆PDFダウンロードボタン（機械工事・複合工事のみ）
        if category != "電気工事":
            st.subheader("📐 2. 工事概要 概略図面（A4図面枠付き）")
            st.download_button(
                label="📥 概略図面をPDFでダウンロード（A4横）",
                data=pdf_bytes,
                file_name="kouji_drawing.pdf",
                mime="application/pdf",
                type="primary",
            )
            st.image(png_bytes, caption="概略図面プレビュー（上のボタンからPDF保存できます）", use_container_width=True)

        with st.expander("Step 1 の抽出データ（JSON）を見る"):
            st.json(req_data.model_dump())

if __name__ == "__main__":
    main()
