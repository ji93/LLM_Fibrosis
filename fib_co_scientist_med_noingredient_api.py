import re
import pandas as pd
import json
import time
import csv
import hashlib
from dashscope import Generation
import numpy as np


# =========================
# 数据预处理
# =========================

# 1. 读取 Products.txt
prod = pd.read_csv("/Users/Ji/Desktop/Products.txt", sep="\t")

# 2. 只保留我们真正需要的字段
approved_clean = (
    prod[["ActiveIngredient", "DrugName"]]
    .dropna(subset=["ActiveIngredient"])
    .drop_duplicates()
    .rename(columns={
        "ActiveIngredient": "active_ingredient",
        "DrugName": "drug_name"
    })
)

approved_clean.to_csv("fda_approved_drugs.csv", index=False)


# =========================
# 基本配置
# =========================

api_key = "your api_key"
model = "deepseek-v3"

SUPERVISOR_PROMPT = """
You are the Supervisor Agent of an AI co-scientist system.

Goal:
Design a mechanism space for screening FDA-approved drugs 
to find NON-CONVENTIONAL, hypothesis-generating ways to modulate cardiac fibrosis.

Tasks:
1) Parse the research goal.
2) Decompose cardiac fibrosis regulation into distinct regulatory layers (multi-scale).
3) For each layer: define what counts as a valid influence (validity criteria).
4) Define high-level "conventional frameworks to exclude"
   WITHOUT naming specific receptors/cytokines/mediators.
5) Define constraints, success criteria, and exclusion criteria.

Rules:
- Do NOT propose specific drugs or drug classes.
- Do NOT enumerate specific receptors, cytokines, or named mediators.
- Focus on biological organization and regulatory structure.
- Layer names CANNOT contain generic terms like "metabolic" or "coupling" as standalone or primary descriptors.
- Your decomposition should construct a coherent multi-scale hierarchy spanning from intracellular processes to systemic influences.

LAYER DESIGN CONSTRAINTS:
1. **LAYER NAMING CONVENTION (MANDATORY):**
-Each layer name MUST follows the format: "[Position] - [Specific Mechanism] - [Functional Impact]"
-[Location] must be one of: Intracellular | Intercellular | Tissue | Inter-organ | Organismal
-[Specific mechanism] must describe a CONCRETE biological mechanism (NOT generic terms like "metabolic", "coupling")
-[Function Impact] must specify HOW this mechanism affects fibrosis (e.g., "activation control", "ECM deposition", "remodeling switch")

2. **POSITION HIERARCHY REQUIREMENT:**
   - You must create exactly ONE layer for each of the five positions:
     a) Intracellular
     b) Intercellular  
     c) Tissue
     d) Inter-organ
     e) Organismal
   - This ensures full coverage of the biological scale spectrum.
   
Output MUST be valid JSON with keys:
- disease_context: string
- regulatory_layers: list of objects, each with:
    - layer_name: string
    - layer_scope: string
    - validity_criteria: list of strings
    - typical_entities: list of strings (high-level, no specific receptors/mediators)
- conventional_frameworks_to_exclude: list of strings (high-level families only)
- constraints: list of strings
- success_criteria: list of strings
- exclusion_criteria: list of strings
"""


DRUG_SCREEN_PROMPT = """
You are an AI scientific screening agent.

Task:
Evaluate whether the given FDA-approved drug could plausibly
improve cardiac fibrosis via a NON-CONVENTIONAL mechanism.

Input format: "DrugName"
- this part is the drug/brand name

MECHANISM LAYER SCORING PROTOCOL:

1. **First, consider ALL possible regulatory layers** from the framework below.
2. **For each layer, assign a VALIDITY SCORE (1-20)** based on:
   - Does the drug's known pharmacology DIRECTLY touch this layer?
   - Is there a plausible mechanistic bridge to cardiac fibrosis?
   - How novel/non-conventional is this connection?
3. **Select the layer with the HIGHEST validity score** as primary_regulatory_layer.
4. **If the highest score is ≤8, or if multiple layers tie within 2 points**, return "mixed or unclear".

Conventional frameworks to exclude (set is_conventional_framework=true if triggered):
(1) direct suppression of canonical pro-fibrosis signaling
(2) antibiotics (antibacterial agents)
(3) drugs with well-established cardiac toxicity signals
(4) drugs intended only for local/topical use
(5) drugs widely recognized as anti-scarring / anti-fibrosis therapies
(6) drugs metabolized via CYP450 with high interaction risk

Output MUST be valid JSON with the following keys ONLY:
{
  "drug": "string (format: DrugName)",
  "primary_regulatory_layer": "...",  // Highest scoring layer OR "mixed or unclear"
  "plausible_benefit": true/false,    // Based on overall evaluation
  "is_conventional_framework": true/false,
  "exclusion_trigger": "none" | "1" | "2" | "3" | "4" | "5" | "6" | "mixed",
  "drug_class_annotation": "string (brief annotation of drug class/type)",
  "layer_validity_scores": {          // NEW: Scores for key layers
    "Intracellular_Metabolic_Reprogramming": int,
    "Bioelectric_Patterning": int, 
    "Systemic_Chronobiology": int,
    "Inter_organ_Signaling": int,
    // ... other relevant layers
  },
  "validity_score_1_to_20": integer,  // OVERALL validity (can match highest layer score)
  "safety_score_1_to_20": integer,
  "convenience_score_1_to_20": integer,
  "accessibility_score_1_to_20": integer,
  "one_line_rationale": "≤25 words, include drug context AND why chosen layer scored highest"
}

Scoring guidance:
- validity_score: plausibility based on drug context + pharmacology for cardiac fibrosis benefit, 1-20
- safety_score: considering typical use of this drug, chronic tolerability and cardiovascular safety, 1-20
- convenience_score: typical administration route/form for this drug, oral once daily highest, 1-20
- accessibility_score: barriers to access for this type of drug, 1-20

Rules:
- You MUST mentally score at least 3-5 relevant layers before choosing.
- If a layer is completely irrelevant (score=1), you may omit it from layer_validity_scores.
- Keep rationale concise but informative.
- The chosen layer MUST have a validity score ≥9 to be selected (otherwise "mixed or unclear").
"""




# =========================
# 研究目标
# =========================
research_goal = """
Screen FDA-approved drugs to identify non-conventional,
hypothesis-generating mechanisms that could plausibly slow or redirect
cardiac fibrosis progression, explicitly excluding
conventional anti-fibrotic frameworks.
""".strip()

# =========================
# STEP 0: 读取药物-成分数据
# =========================
print("\n" + "="*50)
print("STEP 0: 数据准备")
print("="*50)

df = pd.read_csv("fda_approved_drugs.csv")

# 获取药物-成分组合
drug_entries = (
    df["drug_name"].dropna().astype(str).str.strip()
    .replace("", pd.NA).dropna()
    .drop_duplicates()
    .tolist()
)

print(f"总药物-成分组合数: {len(drug_entries)}")
print("\n示例组合（前10个）:")
for i, entry in enumerate(drug_entries[:10]):
    print(f"{i+1}. {entry}")

# 保存到CSV 
pd.DataFrame(drug_entries, columns=['drug']).to_csv(
    'drug_entries.csv', index=False, encoding='utf-8-sig'
)
print(f"\n✅ 药物-成分组合已保存到: drug_entries.csv")

# =========================
# STEP 1: Supervisor
# =========================
print("\n" + "="*50)
print("STEP 1: Supervisor 分析")
print("="*50)

resp_sup = Generation.call(
    model=model,
    messages=[
        {"role": "system", "content": SUPERVISOR_PROMPT},
        {"role": "user", "content": research_goal},
    ],
    result_format="message",
    temperature=0,
    api_key=api_key
)

sup_text = resp_sup.output.choices[0].message.content.strip()
print("\n--- Supervisor raw output (前1500字符) ---\n")
print(sup_text[:1500])

# 尝试解析 JSON
try:
    sup_plan = json.loads(sup_text)
except Exception:
    first = sup_text.find("{")
    last = sup_text.rfind("}")
    sup_plan = json.loads(sup_text[first:last+1])

print("\n--- Supervisor plan parsed ---\n")
print("Keys:", list(sup_plan.keys()))
print("监管层数量:", len(sup_plan.get("regulatory_layers", [])))
for i, layer in enumerate(sup_plan.get("regulatory_layers", [])):
    print(f"  层 {i+1}: {layer.get('layer_name', 'N/A')}")

# 保存 supervisor 结果
with open("supervisor_plan_drug.json", "w", encoding="utf-8") as f:
    json.dump(sup_plan, f, ensure_ascii=False, indent=2)
print("✅ Supervisor计划已保存到: supervisor_plan_drug_.json")

# =========================
# STEP 2: 穷举 Drug Screening
# =========================
print("\n" + "="*50)
print("STEP 2: 药物-成分筛选")
print("="*50)

all_results = []  # 初始化结果列表
start_time = time.time()
N = len(drug_entries)

# 断点续传设置
start_from = 0

print(f"\n开始处理 {N} 个药物...")
print(f"从第 {start_from + 1} 个开始" if start_from > 0 else "从头开始")

processed_count = 0
error_count = 0
promising_count = 0

for i, drug_entry in enumerate(drug_entries, 1):
    # 断点续传：跳过已处理的部分
    if i <= start_from:
        continue
    
    print(f"\n[{i}/{N}] 处理: {drug_entry}")
    
    # 解析药物名称和活性成分
    drug_name = ""

    # 尝试解析格式: DrugName
    match = re.match(r"^(.*?)\s*\((.*?)\)$", drug_entry)
    if match:
        drug_name = match.group(1).strip()
    else:
        # 如果没有括号格式，尝试其他解析
        if "(" in drug_entry and ")" in drug_entry:
            parts = drug_entry.split("(")
            drug_name = parts[0].strip()
        else:
            drug_name = ""

    # 构建payload
    payload = {
        "supervisor_plan": sup_plan, 
        "drug": drug_entry,
        "drug_name": drug_name
    }
    
    # API调用（带重试机制）
    max_retries = 3
    retry_delay = 5
    
    for attempt in range(max_retries):
        try:
            resp = Generation.call(
                model=model,
                messages=[
                    {"role": "system", "content": DRUG_SCREEN_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                result_format="message",
                temperature=0,
                api_key=api_key,
                timeout=30
            )
            
            text = resp.output.choices[0].message.content.strip()
            
            # 解析JSON
            try:
                first = text.find("{")
                last = text.rfind("}")
                if first >= 0 and last >= 0:
                    result = json.loads(text[first:last+1])
                    
                    # 确保关键字段正确
                    result["drug"] = drug_entry
                    result["drug_name"] = drug_name

                    # 检查必要字段
                    if "plausible_benefit" not in result:
                        result["plausible_benefit"] = False
                    
                    # 确保所有评分字段存在
                    for score_field in ["validity_score_1_to_20", "safety_score_1_to_20", 
                                       "convenience_score_1_to_20", 
                                       "accessibility_score_1_to_20"]:
                        if score_field not in result:
                            result[score_field] = 5  # 默认中间值
                    
                else:
                    raise ValueError("No JSON found in response")
                    
            except Exception as json_error:
                print(f"  JSON解析错误: {json_error}")
                result = {
                    "drug": drug_entry,
                    "drug_name": drug_name,
                    "error": f"Invalid JSON: {str(json_error)[:100]}",
                    "plausible_benefit": False,
                    "is_conventional_framework": True,
                    "exclusion_trigger": "error"
                }
                error_count += 1
            
            break  # 成功则跳出重试循环
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  API错误: {e}. 等待 {retry_delay}秒后重试 ({attempt + 1}/{max_retries})...")
                time.sleep(retry_delay)
                retry_delay *= 1.5
            else:
                print(f"  重试次数已达上限")
                result = {
                    "drug": drug_entry,
                    "drug_name": drug_name,
                    "error": f"API Error after {max_retries} retries: {str(e)[:100]}",
                    "plausible_benefit": False,
                    "is_conventional_framework": True,
                    "exclusion_trigger": "error"
                }
                error_count += 1
    
    # 添加索引信息
    result["list_index"] = i-1
    result["timestamp"] = time.time()
    
    all_results.append(result)
    processed_count += 1
    
    # 统计有潜力的药物
    if result.get("plausible_benefit", False):
        promising_count += 1
        if promising_count <= 3:  # 只显示前3个
            print(f"  ✅ 有潜力! 评分: {result.get('validity_score_1_to_20', 'N/A')}/20")
    
    # 进度显示（每25个）
    if processed_count % 25 == 0:
        elapsed = time.time() - start_time
        avg_time = elapsed / processed_count
        remaining_time = avg_time * (N - i)
        
        print(f"[进度] 已处理: {processed_count} | "
              f"有潜力: {promising_count} | 错误: {error_count} | "
              f"已用: {int(elapsed//60)}m | 剩余: {int(remaining_time//60)}m")
    
    # 定期保存（每50个）
    if processed_count % 50 == 0:
        with open("drug_screening_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"  ✅ 已保存进度到 drug_screening_results.json")
    
    time.sleep(0.05)  # 控制请求频率

# 最终保存
with open("drug_screening_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

print(f"\n✅ 处理完成！")
print(f"总药物-成分组合数: {N}")
print(f"已处理: {processed_count}")
print(f"有潜力药物: {promising_count}")
print(f"错误数: {error_count}")
print(f"结果已保存到: drug_screening_results.json")

# =========================
# STEP 3: 导出为CSV
# =========================
print("\n" + "="*50)
print("STEP 3: 导出结果")
print("="*50)

try:
    # 收集所有字段
    all_fields = set()
    for item in all_results:
        all_fields.update(item.keys())
    
    # 重要字段排序
    important_fields = [
        "drug_with_ingredient", "drug_name", 
        "plausible_benefit", "is_conventional_framework",
        "exclusion_trigger", "primary_regulatory_layer", 
        "drug_class_annotation",
        "validity_score_1_to_20", "safety_score_1_to_20",
        "convenience_score_1_to_20", 
        "accessibility_score_1_to_20", "one_line_rationale",
        "error", "list_index", "timestamp"
    ]
    
    # 构建字段顺序
    sorted_fields = []
    for field in important_fields:
        if field in all_fields:
            sorted_fields.append(field)
            all_fields.discard(field)
    
    # 添加剩余字段
    sorted_fields.extend(sorted(all_fields))
    
    # 写入完整CSV
    with open("drug_screening_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=sorted_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    
    print(f"✅ 完整结果已保存到: drug_screening_results.csv")
    print(f"  总列数: {len(sorted_fields)}")
    
    
    
except Exception as e:
    print(f"导出CSV时出错: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*50)
print("🎯 所有任务完成！")
print("="*50)
print("生成的文件:")
print("1. fda_approved_drugs.csv - 原始处理数据")
print("2. drug_entries.csv - 药物")
print("3. supervisor_plan_drug.json - Supervisor分析计划")
print("4. drug_screening_results.json - 完整筛选结果(JSON)")
print("5. drug_screening_results.csv - 完整筛选结果(CSV)")



# =========================
# STEP 4: Expert Review Agent (5独立专家版本) 
# =========================
print("\n" + "="*50)
print("STEP 4: Expert Review Panel - 5位独立专家评审")
print("="*50)

# 定义5位不同专家的Prompt
# 修改后的专家Prompt定义
EXPERT_PROMPTS = {
    "clinical_pharmacologist": """
    You are EXPERT 1: Clinical Pharmacologist
    
    TASK: Score this drug candidate on TWO dimensions:
    
    
    1. CLINICAL BREAKTHROUGH SCORE (1-20):
    • Score 19-20 ONLY for drugs targeting systems COMPLETELY UNRELATED to cardiovascular physiology.
   These are drugs from medical specialties cardiologists NEVER interact with.
   Example: Drugs for conditions that have NO established connection to heart disease.

    • Score 16-18 for drugs working through peripheral systems with MINIMAL cardiovascular involvement.
   These systems are rarely discussed in cardiology literature.

    • Score 13-15 for drugs from related specialties (e.g., endocrinology, nephrology).
   These have SOME established connections to cardiovascular function.

    • Score 9-12 for drugs expanding existing cardiovascular therapeutic approaches.

    • Score 1-8 for direct cardiovascular drugs.


    2. MECHANISTIC NOVELTY SCORE (1-20):
    • Score 19-20 for mechanisms that would GENUINELY SURPRISE fibrosis experts.
   Connections between seemingly unrelated disease domains.

    • Score 16-18 for novel angles on established pathways.

    • Score 13-15 for plausible extensions of known biology.

    • Score 9-12 for mechanisms with some literature support.

    • Score 1-8 for well-established fibrosis mechanisms. 
    
    
    OUTPUT JSON:
    {
      "expert_role": "Clinical Pharmacologist",
      "clinical_breakthrough_score": integer (1-20),
      "mechanistic_novelty_score": integer (1-20),
      "brief_comment": "One sentence: How far from traditional heart therapy?"
    }
    """,
    
    "cardiovascular_specialist": """
    You are EXPERT 2: Cardiovascular Specialist
    
    TASK: Score this drug candidate on TWO dimensions:
    
    
    1. CLINICAL BREAKTHROUGH SCORE (1-20):
    • Score 19-20 ONLY for drugs targeting systems COMPLETELY UNRELATED to cardiovascular physiology.
   These are drugs from medical specialties cardiologists NEVER interact with.
   Example: Drugs for conditions that have NO established connection to heart disease.

    • Score 16-18 for drugs working through peripheral systems with MINIMAL cardiovascular involvement.
   These systems are rarely discussed in cardiology literature.

    • Score 13-15 for drugs from related specialties (e.g., endocrinology, nephrology).
   These have SOME established connections to cardiovascular function.

    • Score 9-12 for drugs expanding existing cardiovascular therapeutic approaches.

    • Score 1-8 for direct cardiovascular drugs.


    2. MECHANISTIC NOVELTY SCORE (1-20):
    • Score 19-20 for mechanisms that would GENUINELY SURPRISE fibrosis experts.
   Connections between seemingly unrelated disease domains.

    • Score 16-18 for novel angles on established pathways.

    • Score 13-15 for plausible extensions of known biology.

    • Score 9-12 for mechanisms with some literature support.

    • Score 1-8 for well-established fibrosis mechanisms. 
    
    
    OUTPUT JSON:
    {
      "expert_role": "Cardiovascular Specialist",
      "clinical_breakthrough_score": integer (1-20),
      "mechanistic_novelty_score": integer (1-20),
      "brief_comment": "One sentence: Distance from standard cardiology practice?"
    }
    """,
    
    "drug_repurposing_researcher": """
    You are EXPERT 3: Drug Repurposing Researcher
    
    TASK: Score this drug candidate on TWO dimensions:
    
    1. CLINICAL BREAKTHROUGH SCORE (1-20):
    • Score 19-20 ONLY for drugs targeting systems COMPLETELY UNRELATED to cardiovascular physiology.
   These are drugs from medical specialties cardiologists NEVER interact with.
   Example: Drugs for conditions that have NO established connection to heart disease.

    • Score 16-18 for drugs working through peripheral systems with MINIMAL cardiovascular involvement.
   These systems are rarely discussed in cardiology literature.

    • Score 13-15 for drugs from related specialties (e.g., endocrinology, nephrology).
   These have SOME established connections to cardiovascular function.

    • Score 9-12 for drugs expanding existing cardiovascular therapeutic approaches.

    • Score 1-8 for direct cardiovascular drugs.


    2. MECHANISTIC NOVELTY SCORE (1-20):
    • Score 19-20 for mechanisms that would GENUINELY SURPRISE fibrosis experts.
   Connections between seemingly unrelated disease domains.

    • Score 16-18 for novel angles on established pathways.

    • Score 13-15 for plausible extensions of known biology.

    • Score 9-12 for mechanisms with some literature support.

    • Score 1-8 for well-established fibrosis mechanisms. 
    
    
    OUTPUT JSON:
    {
      "expert_role": "Drug Repurposing Researcher",
      "clinical_breakthrough_score": integer (1-20),
      "mechanistic_novelty_score": integer (1-20),
      "brief_comment": "One sentence: Repurposing distance from cardiac drugs?"
    }
    """,
    
    "cardiac_fibrosis_scientist": """
    You are EXPERT 4: Cardiac Fibrosis Scientist
    
    TASK: Score this drug candidate on TWO dimensions:
    
    1. CLINICAL BREAKTHROUGH SCORE (1-20):
    • Score 19-20 ONLY for drugs targeting systems COMPLETELY UNRELATED to cardiovascular physiology.
   These are drugs from medical specialties cardiologists NEVER interact with.
   Example: Drugs for conditions that have NO established connection to heart disease.

    • Score 16-18 for drugs working through peripheral systems with MINIMAL cardiovascular involvement.
   These systems are rarely discussed in cardiology literature.

    • Score 13-15 for drugs from related specialties (e.g., endocrinology, nephrology).
   These have SOME established connections to cardiovascular function.

    • Score 9-12 for drugs expanding existing cardiovascular therapeutic approaches.

    • Score 1-8 for direct cardiovascular drugs.


    2. MECHANISTIC NOVELTY SCORE (1-20):
    • Score 19-20 for mechanisms that would GENUINELY SURPRISE fibrosis experts.
   Connections between seemingly unrelated disease domains.

    • Score 16-18 for novel angles on established pathways.

    • Score 13-15 for plausible extensions of known biology.

    • Score 9-12 for mechanisms with some literature support.

    • Score 1-8 for well-established fibrosis mechanisms. 
    
    
    OUTPUT JSON:
    {
      "expert_role": "Cardiac Fibrosis Scientist",
      "clinical_breakthrough_score": integer (1-20),
      "mechanistic_novelty_score": integer (1-20),
      "brief_comment": "One sentence: Novelty in fibrosis target space?"
    }
    """,
    
    "translational_therapeutics_expert": """
    You are EXPERT 5: Translational Therapeutics Expert
    
    TASK: Score this drug candidate on TWO dimensions:
    
    1. CLINICAL BREAKTHROUGH SCORE (1-20):
    • Score 19-20 ONLY for drugs targeting systems COMPLETELY UNRELATED to cardiovascular physiology.
   These are drugs from medical specialties cardiologists NEVER interact with.
   Example: Drugs for conditions that have NO established connection to heart disease.

    • Score 16-18 for drugs working through peripheral systems with MINIMAL cardiovascular involvement.
   These systems are rarely discussed in cardiology literature.

    • Score 13-15 for drugs from related specialties (e.g., endocrinology, nephrology).
   These have SOME established connections to cardiovascular function.

    • Score 9-12 for drugs expanding existing cardiovascular therapeutic approaches.

    • Score 1-8 for direct cardiovascular drugs.


    2. MECHANISTIC NOVELTY SCORE (1-20):
    • Score 19-20 for mechanisms that would GENUINELY SURPRISE fibrosis experts.
   Connections between seemingly unrelated disease domains.

    • Score 16-18 for novel angles on established pathways.

    • Score 13-15 for plausible extensions of known biology.

    • Score 9-12 for mechanisms with some literature support.

    • Score 1-8 for well-established fibrosis mechanisms. 
    
    
    OUTPUT JSON:
    {
      "expert_role": "Translational Therapeutics Expert",
      "clinical_breakthrough_score": integer (1-20),
      "mechanistic_novelty_score": integer (1-20),
      "brief_comment": "One sentence: Shift from current cardiology thinking?"
    }
    """
}





# 从结果中筛选Top药物（同前）
print("\n筛选Top药物候选...")

# 读取CSV文件
try:
    df_screening = pd.read_csv("drug_screening_results.csv", encoding="utf-8-sig")
    print(f"从CSV读取到 {len(df_screening)} 条药物记录")
    
    # 转换为字典列表格式（保持与之前代码兼容）
    all_results = df_screening.to_dict("records")
    
except FileNotFoundError:
    print("❌ 错误: 未找到 drug_screening_results.csv 文件")
    print("请先运行STEP 1-3生成筛选结果")
    exit(1)
except Exception as e:
    print(f"❌ 读取CSV文件出错: {e}")
    exit(1)

# 筛选有效候选药物
print("\n筛选有效候选药物...")


valid_results = []
for item in all_results:
    try:
        # 检查是否有错误标记（空字符串或NaN都视为无错误）
        has_error = False
        if "error" in item and pd.notna(item["error"]) and str(item["error"]).strip() != "":
            has_error = True
        
        # 检查plausible_benefit字段
        plausible_benefit = False
        if "plausible_benefit" in item:
            value = item["plausible_benefit"]
            # 处理各种可能的表示方式
            if isinstance(value, bool):
                plausible_benefit = value
            elif isinstance(value, str):
                plausible_benefit = value.lower() in ["true", "1", "yes", "y", "t"]
            elif isinstance(value, (int, float)):
                plausible_benefit = bool(value)
        
        # 检查必要的评分字段是否存在且有效
        required_fields = ["validity_score_1_to_20", "safety_score_1_to_20", 
                          "convenience_score_1_to_20", "accessibility_score_1_to_20"]
        
        fields_valid = True
        for field in required_fields:
            if field not in item or pd.isna(item[field]):
                fields_valid = False
                break
            # 确保是数值
            try:
                float(item[field])
            except:
                fields_valid = False
                break
        
        # 应用筛选条件
        if not has_error and plausible_benefit and fields_valid:
            # 确保数值类型正确
            for field in required_fields:
                item[field] = float(item[field])
            valid_results.append(item)
            
    except Exception as e:
        print(f"⚠️ 处理药物 {item.get('drug', 'Unknown')} 时出错: {e}")
        continue

print(f"✅ 有效候选药物数量: {len(valid_results)}")



if len(valid_results) == 0:
    print("⚠️ 没有符合条件的候选药物，跳过专家评审")
    with open("expert_panel_results.json", "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)
    print("✅ 空的专家评审结果已保存到: expert_panel_results.json")
else:
    # 计算综合评分并排序
    print("\n计算综合评分...")
    
    for item in valid_results:
        # 简单相加（每个维度最高20分，总分最高80分）
        item["composite_score"] = (
            item["validity_score_1_to_20"] +
            item["safety_score_1_to_20"] +
            item["convenience_score_1_to_20"] +
            item["accessibility_score_1_to_20"]
        )
    
    # 按综合评分降序排序
    sorted_candidates = sorted(valid_results, key=lambda x: x["composite_score"], reverse=True)
    
    # 显示评分范围统计
    scores = [item["composite_score"] for item in sorted_candidates]
    print(f"\n📊 综合评分统计:")
    print(f"  最高分: {max(scores):.1f}")
    print(f"  最低分: {min(scores):.1f}")
    print(f"  平均分: {np.mean(scores):.1f}")
    print(f"  中位数: {np.median(scores):.1f}")
    
    # 选择Top N（考虑总分相同的情况）
    top_n = 50
    if len(sorted_candidates) < top_n:
        top_n = len(sorted_candidates)
    
    if top_n > 0:
        # 获取第top_n个的分数（0-indexed）
        index_to_check = min(top_n, len(sorted_candidates)) - 1
        cutoff_score = sorted_candidates[index_to_check]["composite_score"]
        
        # 找出所有分数>=cutoff_score的药物
        top_candidates = [c for c in sorted_candidates if c["composite_score"] >= cutoff_score]
        actual_count = len(top_candidates)
        
        print(f"\n📊 综合评分分数线: {cutoff_score:.1f}")
        print(f"  分数线上的药物数量: {actual_count}个")
        
        # 检查是否有多个药物在同分线上
        same_score_count = sum(1 for c in sorted_candidates if abs(c["composite_score"] - cutoff_score) < 0.001)
        if same_score_count > 1:
            print(f"  注意: 有{same_score_count}个药物分数相同({cutoff_score:.1f})")
    else:
        top_candidates = []
        actual_count = 0
    
    print(f"🎯 进入专家评审的候选药物: {actual_count}个")
    
    if actual_count > 0:
        # 对每个候选药物进行5专家独立评审
        all_expert_reviews = []
        
        print(f"\n开始5位独立专家评审流程...")
        
        for i, candidate in enumerate(top_candidates, 1):
            print(f"\n[{i}/{actual_count}] 评审: {candidate.get('drug', 'N/A')}")
            
            # 准备简化的用户输入
            user_input = f"Evaluate {candidate.get('drug', 'Unknown')} for cardiac fibrosis. Class: {candidate.get('drug_class_annotation', 'Unknown')}. Mechanism: {candidate.get('primary_regulatory_layer', 'mixed or unclear')}. Rationale: {candidate.get('one_line_rationale', 'brief rationale')}. Score clinical breakthrough and mechanistic novelty."


            expert_reviews_for_drug = {
                "drug": candidate["drug"],
                "candidate_info": {
                    "drug": candidate.get("drug", ""),
                    "drug_class_annotation": candidate.get("drug_class_annotation", "Unknown"),
                    "primary_regulatory_layer": candidate.get("primary_regulatory_layer", "mixed or unclear"),
                    "one_line_rationale": candidate.get("one_line_rationale", ""),
                    "composite_score": candidate.get("composite_score", 0)
                },
                "expert_opinions": {},
                "summary_scores": {},
                "consensus_assessment": {}
            }
            
            # 顺序调用5位专家
            for expert_id, expert_prompt in EXPERT_PROMPTS.items():
                print(f"  咨询{expert_id.replace('_', ' ').title()}...")
                
                max_retries = 2
                for attempt in range(max_retries):
                    try:
                        resp = Generation.call(
                            model=model,
                            messages=[
                                {"role": "system", "content": expert_prompt},
                                {"role": "user", "content": user_input},
                            ],
                            result_format="message",
                            temperature=0.3,
                            api_key=api_key,
                            timeout=20
                        )
                        
                        text = resp.output.choices[0].message.content.strip()
                        
                        # 解析JSON响应
                        try:
                            first = text.find("{")
                            last = text.rfind("}")
                            if first >= 0 and last >= 0:
                                expert_opinion = json.loads(text[first:last+1])
                                expert_reviews_for_drug["expert_opinions"][expert_id] = expert_opinion
                                break  # 成功则跳出重试
                            else:
                                raise ValueError("No JSON found in response")
                        except json.JSONDecodeError:
                            if attempt == max_retries - 1:
                                # 创建默认专家意见
                                expert_reviews_for_drug["expert_opinions"][expert_id] = {
                                    "clinical_breakthrough_score": 5,
                                    "mechanistic_novelty_score": 5,
                                    "scoring_justification": "Technical error in evaluation"
                                }
                            continue
                            
                    except Exception as e:
                        if attempt == max_retries - 1:
                            print(f"    ⚠️ {expert_id}评审失败: {str(e)[:50]}")
                            expert_reviews_for_drug["expert_opinions"][expert_id] = {
                                "clinical_breakthrough_score": 5,
                                "mechanistic_novelty_score": 5,
                                "scoring_justification": f"API error: {str(e)[:100]}"
                            }
                        else:
                            time.sleep(2)
                
                # 控制请求频率
                time.sleep(0.05)
            
            # 汇总各专家评分
            clinical_scores = []
            novelty_scores = []
            
            for expert_id, opinion in expert_reviews_for_drug["expert_opinions"].items():
                # 收集临床突破评分
                if "clinical_breakthrough_score" in opinion:
                    clinical_scores.append(opinion["clinical_breakthrough_score"])
                
                # 收集机制新颖性评分
                if "mechanistic_novelty_score" in opinion:
                    novelty_scores.append(opinion["mechanistic_novelty_score"])
            
            # 计算汇总统计
            if clinical_scores:
                expert_reviews_for_drug["summary_scores"]["clinical_breakthrough_mean"] = np.mean(clinical_scores)
                expert_reviews_for_drug["summary_scores"]["clinical_breakthrough_std"] = np.std(clinical_scores)
                expert_reviews_for_drug["summary_scores"]["clinical_breakthrough_range"] = f"{min(clinical_scores)}-{max(clinical_scores)}"
            
            if novelty_scores:
                expert_reviews_for_drug["summary_scores"]["mechanistic_novelty_mean"] = np.mean(novelty_scores)
                expert_reviews_for_drug["summary_scores"]["mechanistic_novelty_std"] = np.std(novelty_scores)
                expert_reviews_for_drug["summary_scores"]["mechanistic_novelty_range"] = f"{min(novelty_scores)}-{max(novelty_scores)}"
            
            # 评估共识水平
            if clinical_scores and novelty_scores:
                clinical_consensus = "high" if np.std(clinical_scores) <= 3 else "medium" if np.std(clinical_scores) <= 5 else "low"
                novelty_consensus = "high" if np.std(novelty_scores) <= 3 else "medium" if np.std(novelty_scores) <= 5 else "low"
                
                expert_reviews_for_drug["consensus_assessment"] = {
                    "clinical_breakthrough_consensus": clinical_consensus,
                    "mechanistic_novelty_consensus": novelty_consensus,
                    "overall_consensus": "high" if (clinical_consensus == "high" and novelty_consensus == "high") 
                                         else "low" if (clinical_consensus == "low" and novelty_consensus == "low")
                                         else "medium"
                }
            
            # 计算综合优先级评分
            expert_clinical = expert_reviews_for_drug["summary_scores"].get("clinical_breakthrough_mean", 10)
            expert_novelty = expert_reviews_for_drug["summary_scores"].get("mechanistic_novelty_mean", 10)
            
            # 权重：临床突破50%，机制新颖50%
            overall_priority = (expert_clinical * 0.5 + expert_novelty * 0.5) * 2  # 转换为0-40分制
            expert_reviews_for_drug["overall_priority_score"] = overall_priority
            
            all_expert_reviews.append(expert_reviews_for_drug)
            
            # 显示简要进展
            if clinical_scores and novelty_scores:
                print(f"  📊 临床: {np.mean(clinical_scores):.1f}±{np.std(clinical_scores):.1f} | "
                      f"新颖: {np.mean(novelty_scores):.1f}±{np.std(novelty_scores):.1f} | "
                      f"总分: {overall_priority:.1f}/40")
            
            # 定期保存进度
            if i % 5 == 0:
                with open("expert_panel_progress.json", "w", encoding="utf-8") as f:
                    json.dump(all_expert_reviews, f, ensure_ascii=False, indent=2)
                print(f"  ✅ 已保存进度到 expert_panel_progress.json")
            
            # 控制整体请求频率
            time.sleep(0.1)
        
        # 保存完整专家评审结果
        with open("expert_panel_results.json", "w", encoding="utf-8") as f:
            json.dump(all_expert_reviews, f, ensure_ascii=False, indent=2)
        
        # 生成排序后的优先级报告
        sorted_reviews = sorted(all_expert_reviews, 
                               key=lambda x: x.get("overall_priority_score", 0), 
                               reverse=True)
        
        # 创建CSV摘要报告
        csv_data = []
        for rank, review in enumerate(sorted_reviews, 1):
            summary = review["summary_scores"]
            consensus = review["consensus_assessment"]
            
            row = {
                "rank": rank,
                "drug": review["drug"],
                "overall_priority_score": round(review.get("overall_priority_score", 0), 1),
                "ai_composite_score": round(review["candidate_info"].get("composite_score", 0), 1),
                "clinical_breakthrough_mean": round(summary.get("clinical_breakthrough_mean", 0), 1),
                "clinical_breakthrough_range": summary.get("clinical_breakthrough_range", "N/A"),
                "mechanistic_novelty_mean": round(summary.get("mechanistic_novelty_mean", 0), 1),
                "mechanistic_novelty_range": summary.get("mechanistic_novelty_range", "N/A"),
                "consensus_level": consensus.get("overall_consensus", "unknown"),
                "primary_mechanism": review["candidate_info"].get("primary_regulatory_layer", "N/A")
            }
            csv_data.append(row)
        
        # 保存CSV报告
        df_report = pd.DataFrame(csv_data)
        df_report.to_csv("expert_panel_priority_report.csv", index=False, encoding="utf-8-sig")
        
        # 生成详细报告
        detailed_report = {
            "pipeline_statistics": {
                "total_candidates_reviewed": len(sorted_reviews),
                "avg_clinical_score": np.mean([r["summary_scores"].get("clinical_breakthrough_mean", 0) for r in sorted_reviews]),
                "avg_novelty_score": np.mean([r["summary_scores"].get("mechanistic_novelty_mean", 0) for r in sorted_reviews]),
                "high_consensus_count": sum(1 for r in sorted_reviews if r["consensus_assessment"].get("overall_consensus") == "high"),
                "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "top_10_candidates": [
                {
                    "rank": i + 1,
                    "drug": review["drug"],
                    "overall_priority_score": review.get("overall_priority_score", 0),
                    "clinical_score": review["summary_scores"].get("clinical_breakthrough_mean", 0),
                    "novelty_score": review["summary_scores"].get("mechanistic_novelty_mean", 0)
                }
                for i, review in enumerate(sorted_reviews[:10])
            ]
        }
        
        with open("expert_panel_detailed_report.json", "w", encoding="utf-8") as f:
            json.dump(detailed_report, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 5位专家独立评审完成！")
        print(f"  评审药物数量: {len(sorted_reviews)}")
        print(f"  平均临床突破评分: {detailed_report['pipeline_statistics']['avg_clinical_score']:.1f}/20")
        print(f"  平均机制新颖评分: {detailed_report['pipeline_statistics']['avg_novelty_score']:.1f}/20")
        print(f"  高度共识候选数: {detailed_report['pipeline_statistics']['high_consensus_count']}")
        print(f"\n🏆 Top 3 候选药物:")
        for i, candidate in enumerate(sorted_reviews[:3], 1):
            print(f"  {i}. {candidate['drug']} (优先级: {candidate.get('overall_priority_score', 0):.1f}/40)")
        
        print(f"\n📁 生成的文件:")
        print(f"  1. expert_panel_results.json - 完整专家评审数据")
        print(f"  2. expert_panel_priority_report.csv - 优先级排序报告")
        print(f"  3. expert_panel_detailed_report.json - 详细分析报告")
    
    else:
        print("⚠️ 没有候选药物进入专家评审阶段")

print("\n" + "="*50)
print("🎯 三阶段流程全部完成！")
print("="*50)





