import html
import os
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

st.set_page_config(page_title="資材・部品 AI選定システム", page_icon="🏗️", layout="wide")

MODEL_ID = "gemini-3.5-flash-lite"

# ==========================================
# 1. Pydantic スキーマ定義（部品選定・積算用）
# ==========================================
class MaterialRequirement(BaseModel):
    item_name: str = Field(description="必要な部材・部品の名称（例：渦巻ポンプ、ボールバルブ、VVFケーブルなど）")
    specification: str = Field(description="求められる仕様・規格・サイズ・口径・材質・定格など")
    quantity: float = Field(description="必要数量（0より大きい数値のみ）")
    unit: str = Field(description="数量の単位（例：m、個、本、台、組、セットなど）")
    notes: str = Field(default="", description="施工条件や選定上の注意点（ロス見込みや適合規格など）")

class MaterialRequirementsResponse(BaseModel):
    project_summary: str = Field(description="工事概要の簡潔な要約")
    requirements: list[MaterialRequirement] = Field(description="抽出した必要部材のリスト")

class PricedMaterial(BaseModel):
    item_name: str = Field(description="部材名称")
    specification: str = Field(description="選定製品の仕様・規格")
    manufacturer: str = Field(description="実在するメーカー名（電気：パナソニック等 / 機械・配管：ミスミ、キッツ、SMC、エバラ等）")
    model_number: str = Field(description="実在する型式・品番")
    unit_price: int = Field(description="1単位あたりの市場参考単価（日本円・0以上の整数・税抜実勢価格）")
    quantity: float = Field(description="数量（入力された数量をそのまま維持）")
    unit: str = Field(description="単位（入力された単位をそのまま維持）")
    price_basis: str = Field(description="単価の根拠・備考（例：モノタロウ参考価格・税抜、ミスミ標準価格ベース等）")

class PricedMaterialListResponse(BaseModel):
    items: list[PricedMaterial] = Field(description="実在メーカー・型式・単価を調査した部材リスト")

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
# 3. AI選定ロジック（2段階JSON構造化出力）
# ==========================================
def run_selection_ai(memo_text: str, category: str):
    client = get_genai_client()

    if category == "機械工事":
        domain_instruction = """
        【機械工事の積算重要ポイント】
        - 本体機器だけでなく、据付・配管・駆動に必要な「架台、アンカーボルト、防振ゴム、継手（エルボ・チーズ・ユニオン）、フランジ、パッキン、ボルトナット、シールテープ」などの副資材・消耗品も漏れなくリストアップしてください。
        - 配管の口径（A呼称/B呼称）や材質（SGP、SUS304、VP/HIVPなど）、ネジ規格（Rc/Rなど）を明確に指定してください。
        """
    elif category == "電気工事":
        domain_instruction = """
        【電気工事・制御盤シーケンス設計の厳守ルール】
        部品をリストアップする際、単なる言葉の拾い出しではなく、実際に制御盤を製作する電気設計士として以下の回路構成を展開し、**色・接点・相数ごとに必ず行を分けて**計上してください。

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
        """

    else:
        domain_instruction = """
        【電気・機械 複合工事の積算重要ポイント】
        - 機械側の本体・配管・架台・継手類と、電気側の電源・制御回路の両方を体系立てて漏れなく抽出してください。
        - 電気側で「起動・停止ボタン」による運転制御がある場合は、**自己保持回路用の制御リレー・ソケット、制御用ブレーカー、DINレール・配線ダクト等の盤内副資材**も回路構成から逆算して漏れなく計上してください。
        """


    step1_prompt = f"""
あなたは熟練の「{category}」の設計・積算担当者です。
以下の工事概要メモを分析し、施工に必要となる資材・部品のリスト、要求仕様、必要な数量および単位を漏れなく抽出してください。

{domain_instruction}

【共通ルール】
- 数量（quantity）は必ず正の数値で出力してください。
- 単位（unit）は市場で流通・積算される一般的な単位（m, 本, 個, 台, 組, 箱, セット など）にしてください。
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
あなたは建設資材・電材・機械要素部品・配管資材の調達スペシャリストです。
以下のStep 1で抽出された必要部材リスト（JSON）の各項目について、あなたの専門知識をもとに、
日本国内で広く流通している「実在のメーカー名」「実在の型式（品番）」「一般的な市場参考単価（1単位あたりの円単価）」を選定・算出してください。

【メーカー選定の目安】
- 電気・制御部材：パナソニック、未来工業、富士電線工業、日東工業、オムロン、三菱電機 など
- 機械・空圧・FA部材：ミスミ（MISUMI）、SMC、CKD、THK、椿本チエイン、鍋屋バイテック（NBK） など
- 配管・ポンプ・バルブ類：キッツ（KITZ）、荏原製作所（エバラ）、テラル、川本製作所、日立金属、クボタケミックス など

【重要なルール】
1. 架空のメーカーや型式は絶対に出力せず、定番の実在製品を選定してください。
2. unit_price（単価）は「1単位（unit）あたりの価格（日本円・整数）」に換算してください。
3. 可能な限り税抜の標準価格・実勢相場を算出し、その根拠（例：モノタロウ実勢価格ベース、メーカー標準価格ベース等）を price_basis に明記してください。
4. 入力JSONの quantity（数量）および unit（単位）は原則変更しないでください。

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
    return requirements_data, priced_data

# ==========================================
# 4. Webアプリ画面（UI：音声→テキスト自動反映版）
# ==========================================
def main():
    if not check_password():
        return

    st.title("🏗️ 資材・部品 AI選定 概算見積システム")
    st.caption("音声を録音すると下の入力欄に自動で文字起こしされます。内容を確認・修正してから実行できます。")

    if "memo_text" not in st.session_state:
        st.session_state["memo_text"] = ""
    if "last_audio_bytes" not in st.session_state:
        st.session_state["last_audio_bytes"] = None

    category = st.selectbox(
        "工事区分を選択",
        ["電気・機械 複合工事", "電気工事", "機械工事"],
    )

    st.subheader("🎤 1. 音声で入力する（録音すると下の欄に文字が入ります）")
    audio_value = st.audio_input("マイクボタンを押して話し、停止を押すと自動変換されます")

    # 新しい音声が録音されたら即座に文字起こししてテキスト欄へ反映
    if audio_value is not None:
        audio_bytes = audio_value.getvalue()
        if audio_bytes != st.session_state["last_audio_bytes"]:
            st.session_state["last_audio_bytes"] = audio_bytes
            with st.spinner("音声を専門用語に補正して文字起こし中..."):
                try:
                    client = get_genai_client()
                    　　transcribe_prompt = (
                        f"あなたは熟練の{category}の設計・積算担当者です。"
                        "添付された音声を聞き取り、工事の要件・仕様・数量・制御条件を漏れなく正確な専門用語（KIV、MCCB、自己保持、寸動、口径など）で整理したメモ文にしてください。"
                        "なお、顧客名や個人名などの固有名詞が含まれていた場合は伏せてください。"
                        "【重要】「音声を確認しました」「以下の通りです」といった挨拶・前置き・見出し・解説は一切出力せず、整理したメモの本文のみをそのまま出力してください。"
                    )

                    res_audio = client.models.generate_content(
                        model=MODEL_ID,
                        contents=[
                            transcribe_prompt,
                            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                        ],
                    )
                    transcribed = res_audio.text.strip()
                    if st.session_state["memo_text"].strip():
                        st.session_state["memo_text"] = st.session_state["memo_text"].strip() + "\n" + transcribed
                    else:
                        st.session_state["memo_text"] = transcribed
                    st.rerun()
                except Exception as e:
                    st.error(f"音声の文字起こし中にエラーが発生しました: {e}")

    st.subheader("⌨️ 2. 工事概要・現場メモ（確認・手直し可能）")
    memo_text = st.text_area(
        "音声から変換された文字がここに入ります（そのまま手入力・修正も可能です／社外秘・顧客名は入力しないでください）",
        key="memo_text",
        placeholder="例：AC200V 45kW空調機用のインバーター制御盤の新設。盤面ボタンで自己保持運転、電源表示灯と電流計を設置。",
        height=140,
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        run_btn = st.button("AIで部品選定・見積作成を実行", type="primary", use_container_width=True)
    with col2:
        if st.button("入力欄をクリア", use_container_width=True):
            st.session_state["memo_text"] = ""
            st.session_state["last_audio_bytes"] = None
            st.rerun()

    if run_btn:
        if not memo_text.strip():
            st.warning("音声を録音するか、テキストで工事概要を入力してください。")
            return

        with st.spinner("AIが現場条件を分析し、回路構成や型式・市場単価を調査しています（約15〜20秒）..."):
            try:
                req_data, priced_data = run_selection_ai(memo_text.strip(), category)
            except Exception as e:
                st.error(f"エラーが発生しました: {e}")
                return

        st.success("選定と概算見積もりが完了しました！")
        st.info(f"**工事概要の要約：** {req_data.project_summary}")

        rows_html = []
        total_amount = 0
        for idx, item in enumerate(priced_data.items, start=1):
            subtotal = round(item.unit_price * item.quantity)
            total_amount += subtotal
            qty_str = f"{item.quantity:g}"
            rows_html.append(
                f"<tr>"
                f"<td style='text-align:center;'>{idx}</td>"
                f"<td><strong>{html.escape(item.item_name)}</strong></td>"
                f"<td>{html.escape(item.specification)}</td>"
                f"<td>{html.escape(item.manufacturer)}</td>"
                f"<td><code>{html.escape(item.model_number)}</code></td>"
                f"<td style='text-align:right;'>{html.escape(qty_str)}</td>"
                f"<td style='text-align:center;'>{html.escape(item.unit)}</td>"
                f"<td style='text-align:right;'>¥{item.unit_price:,}</td>"
                f"<td style='text-align:right;font-weight:bold;'>¥{subtotal:,}</td>"
                f"<td style='font-size:0.85em;color:#555;'>{html.escape(item.price_basis)}</td>"
                f"</tr>"
            )

        table_html = (
            "<div style='overflow-x:auto;'>"
            "<table style='width:100%;border-collapse:collapse;font-size:0.9em;background:#fff;color:#222;'>"
            "<thead><tr style='background:#24292f;color:#fff;'>"
            "<th style='padding:8px;border:1px solid #444;'>No.</th>"
            "<th style='padding:8px;border:1px solid #444;'>部材名</th>"
            "<th style='padding:8px;border:1px solid #444;'>仕様・規格</th>"
            "<th style='padding:8px;border:1px solid #444;'>メーカー</th>"
            "<th style='padding:8px;border:1px solid #444;'>型式・品番</th>"
            "<th style='padding:8px;border:1px solid #444;'>数量</th>"
            "<th style='padding:8px;border:1px solid #444;'>単位</th>"
            "<th style='padding:8px;border:1px solid #444;'>市場単価</th>"
            "<th style='padding:8px;border:1px solid #444;'>小計</th>"
            "<th style='padding:8px;border:1px solid #444;'>単価根拠・備考</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + f"<tr style='background:#eaf5ff;font-weight:bold;font-size:1.05em;'>"
            f"<td colspan='8' style='padding:10px;text-align:right;border:1px solid #d0d7de;'>合計金額（市場参考価格ベース）</td>"
            f"<td style='padding:10px;text-align:right;color:#0969da;border:1px solid #d0d7de;'>¥{total_amount:,}</td>"
            f"<td style='padding:10px;font-size:0.8em;font-weight:normal;color:#57606a;border:1px solid #d0d7de;'>※参考価格です</td>"
            f"</tr></tbody></table></div>"
        )
        st.markdown(table_html, unsafe_allow_html=True)

        with st.expander("Step 1 の抽出データ（JSON）と選定メモを見る"):
            st.json(req_data.model_dump())

if __name__ == "__main__":
    main()
