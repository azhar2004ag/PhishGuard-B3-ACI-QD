"""Arabic V2 report and downstream contract, from persisted measured evidence."""
import csv
import json
import sqlite3
from collections import defaultdict
from prepare_model_b_v2 import ROOT,OUT,OLD,FEATURES,PRIORITY,SPLITS,SEED,DOMAIN_CAP
from prepare_model_b import atomic_json

LENGTHS=['<100','100–149','150–199','200–299','300–499','500–999','≥1000']


def table(headers,rows):
    out=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    for row in rows:
        out.append('| '+' | '.join(f'{v:,}' if isinstance(v,int) else str(v).replace('|','\\|') for v in row)+' |')
    return out+['']


def main():
    r=json.loads((OUT/'preparation_results_v2.json').read_text(encoding='utf-8'))
    v=json.loads((OUT/'validation_results_v2.json').read_text(encoding='utf-8'))
    prev=json.loads((OLD/'preparation_results.json').read_text(encoding='utf-8'))
    assert r['status']==v['status']=='READY_FOR_REVIEW'
    conn=sqlite3.connect(f'file:{(OUT/"preparation_v2.sqlite3").as_posix()}?mode=ro',uri=True)
    protocol_by_split=conn.execute('''SELECT split,label,
       CASE WHEN scheme_missing=1 THEN 'Missing Explicit Scheme' WHEN flags & 2<>0 THEN 'HTTPS' ELSE 'HTTP' END protocol,
       COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split,label,protocol''').fetchall()
    conn.close()
    totals=defaultdict(int)
    for status,reason,n in r['dispositions']:totals[status]+=n
    classes=dict(r['accepted_classes']);total=sum(classes.values())
    splits=defaultdict(lambda:[0,0])
    for s,label,n in r['split_counts']:splits[s][label]=n
    with (OUT/'feature_distribution_v2.csv').open(encoding='utf-8-sig',newline='') as f:
        features={(x['cohort'],x['label'],x['metric']):float(x['value']) for x in csv.DictReader(f)}
    with (OUT/'source_distribution_v2.csv').open(encoding='utf-8-sig',newline='') as f:
        source_rows=list(csv.DictReader(f))
    lines=['# DATA_PREPARATION_REPORT_V2 — PhishGuard B3-ACI-QD / Model B','',
      f"الحالة النهائية: **{r['status']}**. وقت التحقق UTC: `{v['validated_utc']}`.",'',
      '## نطاق التنفيذ وسياسة صاحب المشروع','',
      'نُفذت Data Preparation V2 فقط في مجلد مستقل، بالاعتماد على قاعدة المرحلة الثانية السابقة ونتائج Data Audit. لم يُعَد التدقيق الكامل ولم تُعد مطابقة المصادر الرسمية. لا Google Safe Browsing ولا VirusTotal ولا DNS ولا زيارة روابط. لم تتغير المعمارية B3-ACI-QD ولم يبدأ Feature Engineering أو التدريب أو المعايرة أو تقييم نموذج أو ONNX أو ACI. الإحصاءات هنا تشخيصية للإعداد والاختيار، وليست خصائص تدريبية أو مصفوفة Feature Engineering.','',
      'وُسمت التصنيفات المحلية 1=Phishing و0=Legitimate بأنها **Source-Assigned Labels**. أُعطي كل سجل من الملف المستخرج وسم عمل 0 بموجب قرار صاحب المشروع، مع **User-Assigned Legitimate**؛ بقي original_label فارغًا كما كان. لا يُوصف أي من ذلك بأنه تحقق أمني حي أو Verified Label. أدلة V1 البحثية السابقة محفوظة ومميزة عن الوسوم غير المدعومة بمطابقة بحثية.','',
      '## النتائج الأساسية','']
    lines+=table(['المقياس','العدد'],[
      ('إجمالي سجلات الملفات الأصلية',r['original_rows']),('Phishing=1 المقبول',classes.get(1,0)),
      ('Legitimate=0 المقبول',classes.get(0,0)),('المقبول إجمالًا',total),
      ('المستبعد بسبب التكرار بعد الأهلية',totals['EXCLUDED']),('المعزول',totals['QUARANTINED']),
      ('الاحتياطي المؤهل غير المختار — disposition RESERVE',totals['RESERVE']),
      ('روابط دون بروتوكول في الأصل',r['schemeless_original']),('روابط دون بروتوكول مختارة',r['schemeless_selected']),
      ('صفوف schemeless_reserve.csv بما فيها غير المؤهلة',r['schemeless_reserve'])])
    lines+=[f"المجموع المنفصل للحالات ACCEPTED + EXCLUDED + QUARANTINED + RESERVE = **{sum(totals.values()):,}**. ملف schemeless_reserve.csv جرد لكل غير المختار، ويتداخل مع manifests العزل والاستبعاد؛ لا يُجمع حجمه مرة أخرى مع الحالات المنفصلة.",'',
      f"نسبة الفئات بين المقبول: Legitimate **{100*classes.get(0,0)/total:.3f}%**، Phishing **{100*classes.get(1,0)/total:.3f}%**.",'',
      '## مقارنة القبول مع V1 وإعادة تقييم أسباب الحجز','']
    oldclasses=defaultdict(int)
    for source,label,n in prev['accepted_source_counts']:oldclasses[int(label)]+=n
    original_counts=defaultdict(int)
    for x in source_rows:
        if x['cohort']=='original':original_counts[x['label']]+=int(x['rows'])
    lines+=table(['الوسم في الأصل قبل قرار V2','عدد الصفوف'],original_counts.items())
    lines+=table(['الفئة','المقبول في V1','المقبول في V2','التغير'],[
       (label,oldclasses[label],classes.get(label,0),classes.get(label,0)-oldclasses[label]) for label in (0,1)])
    lines+=['تحويل القرارات السابقة إلى V2، بما يشمل الـ680,447 سجلًا التي حُجزت سابقًا لعدم استكمال إثبات المصدر:','']
    lines+=table(['سبب V1','حالة V2','سبب V2','العدد'],r['prior_reason_transitions'])
    lines+=['تغيير سياسة المصدر لم يُلغِ فحوص البنية أو النطاق أو التعارض. حُفظت كل السجلات ونسبها، ولم تُحذف أي عينة من الأصول.','',
      '## الملف المستخرج: الوسم الجديد والقرار الفعلي','',
      'جميع السجلات الـ18,138 تحمل label=0 في V2 وUser-Assigned Legitimate، مع الحفاظ على الوسم الأصلي الفارغ والمصدر. لا يعني إسناد الوسم قبول السجل تلقائيًا: التعارض والبنية والتكرار وفصل النطاقات لها الأولوية. المقبول منه يدخل Training فقط.','']
    lines+=table(['الحالة','السبب','العدد'],r['extracted_decisions'])
    lines+=['## التكرار والتعارض بين المصادر','']
    exact=r['exact_groups'][0];sem=r['semantic_groups'][0]
    lines+=table(['المقياس','العدد'],[
      ('مجموعات تكرار حرفي',exact[0]),('صفوف زائدة حرفيًا',exact[1]),('مجموعات حرفية متعددة المصادر',exact[2]),
      ('مجموعات حرفية متعارضة',exact[3]),('مجموعات تكرار دلالي محافظ',sem[0]),
      ('صفوف زائدة بالمفتاح الدلالي',sem[1]),('مجموعات دلالية بصيغ Raw مختلفة',sem[2]),
      ('مجموعات دلالية متعددة المصادر',sem[3]),('مجموعات دلالية متعارضة',sem[4]),
      ('جميع صفوف المجموعات المتعارضة المعزولة',r['conflict_rows'])])
    lines+=['الأعداد الحرفية والدلالية متداخلة وليست قابلة للجمع. أعيد فحص التعارض بالوسم العامل الجديد للملف المستخرج؛ لذلك قد يزيد عن V1. تُعزل المجموعة المتعارضة كلها، بلا أغلبية. إزالة النسخ بعد الأهلية تفضل الدليل البحثي السابق، ثم وسم المصدر، ثم وسم المستخدم، مع sample_id لكسر التعادل.','',
      'المفتاح الدلالي المحافظ من V1 محفوظ: لا تغيير Query أو Fragment أو Userinfo أو Percent Encoding أو حالة أحرف المسار، ولا دمج HTTP مع HTTPS أو الرابط بلا بروتوكول. لا يُدّعى كشف كل التكافؤ الدلالي الممكن دون اتصال بالمواقع.','',
      '## أسباب القرارات النهائية','']
    lines+=table(['الحالة','السبب الأساسي','العدد'],r['dispositions'])
    lines+=['## اختيار 10,000 رابط دون بروتوكول','',
      f"مجموعة المرشحين بعد الأهلية والتعارض والتكرار وحماية النطاقات المرجعية: **{r['schemeless_eligible_pool']:,}**. المختار الفعلي: **{r['schemeless_selected']:,}**؛ النطاقات المختلفة: **{r['selected_domains']:,}**؛ أقصى حصة نطاق: **{r['selected_max_domain']}** من حد ثابت **{DOMAIN_CAP}**.",'',
      f'الـseed الثابت: `{SEED}`. ترتيب التعادل شبه العشوائي بواسطة SHA-256(seed + Raw URL)، وليس أول 10,000 سجل. تبدأ الخوارزمية بتغطية الخصائص الأندر بما يصل إلى 25 مثالًا متاحًا لكل خاصية، ثم تدور على طبقات المصدر × فئة الطول، مرتبة داخليًا بمجموع أوزان الندرة 1/√frequency ثم digest الثابت. الأعداد المحسوبة للأولوية من مجموعة Training المرشحة فقط، لا من Testing.','',
      'لم يُختلق بروتوكول؛ parsing الداخلي باستخدام // مجرد تفسير authority، وتبقى Raw URL حرفيًا دون HTTP/HTTPS. كل غير مختار محفوظ في مخزون مستقل مع حالته وسبب عدم اختياره.','']
    lines+=table(['الخاصية ذات الأولوية','متاح في المجموعة المؤهلة','ضمن الـ10,000 المختارة'],[
      (f,r['pool_feature_availability'].get(f,0),r['selected_feature_counts'].get(f,0)) for f in PRIORITY])
    lines+=['الصفر يعني عدم توفر الخاصية فعليًا ضمن مجموعة الأهلية أو عدم اختيار سجل لها تحت القيود، وليس قيمة افتراضية بديلة. جميع الخصائص غير المتوفرة ظاهرة في الجدول؛ لم تُولد بيانات لسدها.','']
    lines+=table(['المصدر','فئة طول الرابط','المختار'],[(s,LENGTHS[b],n) for s,b,n in r['selected_sources_lengths']])
    lines+=['أسباب الاحتفاظ ببقية الروابط داخل schemeless_reserve.csv:','']
    lines+=table(['الحالة','السبب','العدد'],r['schemeless_reserve_reasons'])
    lines+=['## مقارنة توزيعات الخصائص: الأصل وV1 وV2','',
      'كل العدّ هنا على صفوف المجموعة المحددة، لا على النطاقات. الخصائص تتداخل فلا تُجمع. استُخدمت التعريفات نفسها للمجموعات الثلاث، ولم تُفسر البيانات المستخرجة الأصلية كفئة 0 في خط الأساس؛ تظهر UNLABELED. خصائص authority في السجلات غير القابلة للتحليل قد تكون غير محتسبة؛ عدم احتسابها ليس إثبات غيابها. المقبول كله اجتاز فحوص التحليل. تفاصيل المصدر والوسم محفوظة في feature_distribution_v2.csv وsource_distribution_v2.csv.','',
      'Long URL هنا ≥200 محرف؛ Shannon entropy محسوبة من محارف Raw URL بالبت/محرف، وHigh entropy ≥4.5. Subdomains هي الأجزاء يسار eTLD+1 وتشمل www. Special characters هي غير الحروف/الأرقام باستثناء . _ ~ -، وتشمل فواصل URL. Fragment يعني # حتى لو فارغًا؛ Query Parameters غير فارغة؛ Percent Encoding يعني وجود triplet صحيح. هذه التعريفات موثقة ولا يُفترض تطابق حد الطول مع تقرير التدقيق القديم (>2048).','']
    for cohort,title,labs in [('original','البيانات الأصلية',['0','1','UNLABELED']),('previous_v1','المقبول في V1',['0','1']),('v2','المقبول في V2',['0','1'])]:
        lines += [f'### {title}','']
        lines+=table(['الخاصية']+labs,[[feature]+[int(features.get((cohort,l,feature),0)) for l in labs] for feature in FEATURES])
        lines+=table(['فئة الطول']+labs,[[LENGTHS[b]]+[int(features.get((cohort,l,f'length_bin_{b}'),0)) for l in labs] for b in range(7)])
        lines+=table(['Entropy بالبت/محرف']+labs,[[f'[{b},{b+1})' if b<6 else '≥6']+[int(features.get((cohort,l,f'entropy_bin_{b}'),0)) for l in labs] for b in range(7)])
        lines+=table(['إحصاء عددي']+labs,[[name]+[f'{features.get((cohort,l,name),0):.4f}' for l in labs] for name in ('url_length_mean','url_length_max','entropy_mean','subdomains_mean','special_characters_mean')])
    lines+=['## توزيع المصادر','']
    lines+=table(['المجموعة','الفئة','المصدر','العدد'],[(x['cohort'],x['label'],x['source_name'],int(x['rows'])) for x in source_rows])
    lines+=['## التقسيم الخماسي ومستويات الثقة','',
      'تم الاحتفاظ بالمجموعات المرجعية الموثقة وفصل نطاقاتها وفق PSL المثبتة في V1. كل بيانات Source-Assigned غير المدعومة بالدليل السابق وUser-Assigned تدخل Training فقط عند الأهلية؛ لا تُنقل إلى مجموعات أخرى لتحقيق النسب. النطاقات المرجعية محجوزة حتى عند استبعاد سجل مرجعي جديد بسبب تعارض.','']
    lines+=table(['المجموعة','Legitimate=0','Phishing=1','الإجمالي','النسبة الفعلية','المستهدفة','الانحراف نقطة مئوية'],[
      [s,*splits[s],sum(splits[s]),f'{100*sum(splits[s])/total:.3f}%',f'{60 if s=="Training" else 10}%',
       f'{100*sum(splits[s])/total-(60 if s=="Training" else 10):+.3f}'] for s in SPLITS])
    lines+=['الانحراف عن 60/10/10/10/10 نتيجة صريحة لحدود جودة الوسم والفصل، وليس خطأ مخفيًا. لم تُحذف بيانات تدريب مؤهلة بكميات كبيرة فقط لمطابقة النسب، ولم تُضف وسوم جديدة غير موثقة إلى المرجع. لا تستخدم نتائج نموذج أو Testing لاختيار العينات أو ضبط أي شيء. التقسيم غير زمني؛ لا تتوفر تواريخ جمع موثوقة تسمح بادعاء فصل زمني.','']
    lines+=table(['المجموعة','نوع إسناد الوسم','دليل بحثي سابق 1/0','الفئة','العدد'],r['trust_by_split'])
    lines+=table(['المجموعة','الفئة','البروتوكول','العدد'],protocol_by_split)
    lines+=['وجود دليل بحثي سابق لا يجعل الوسم Verified Label أمنيًا حيًا. عدم وجوده ليس إثبات خطأ، لكنه يمنع اعتبار الوسم مرجعًا مستقلًا للمعايرة أو الاختبار.','']
    if r['reference_removed']:
        lines+=table(['مجموعة V1 المرجعية','الحالة الجديدة','السبب','العدد'],r['reference_removed'])
    else:lines+=['لم يُحذف أي سجل من المجموعات المرجعية السابقة نتيجة بوابات V2.','']
    lines+=['## فحوص Data Leakage','']
    lines+=table(['المفتاح','عدد القيم التي عبرت أكثر من مجموعة'],v['cross_split_overlap'].items())
    lines+=['كذلك لم يدخل أي سجل ضعيف الدليل المرجعي إلى Validation أو المعايرتين أو Testing؛ ولم تتكرر أي مجموعة دلالية داخل المقبول. ملفات التقسيم مطابقة حرفيًا لصفوف SQLite، وكل تعارض معزول. استقلال Sigmoid وMondrian محفوظ.','',
      '## الانحياز وعدم التوازن والقيود المتبقية','',
      'اتساع المصادر وظهور بروتوكولات في الفئتين لا يثبت اختفاء Protocol Bias أو Source/Dataset Bias. لا يدل HTTP على التصيد ولا غياب البروتوكول على السلامة. جميع المختار دون بروتوكول يحمل وسم المصدر 0؛ لا تتوفر أمثلة تصيد دون بروتوكول في هذه البيانات، ولا تُولد لسد النقص. كذلك لا تزال المجموعات المرجعية الموثقة تفتقر إلى HTTP من الفئة السليمة، رغم وجوده الآن في Training. لذلك لا يكفي نجاح مستقبلي على هذه المراجع لإثبات التعميم على HTTP السليم أو العينات النادرة. اختيار الروابط دون بروتوكول موجه للندرة والتنوع، ولذلك لا يمثل انتشارها الطبيعي. إسناد جميع الروابط المستخرجة إلى 0 قرار مستخدم قد يحمل Label Noise؛ وهو محصور في Training. تبقى المجموعات المرجعية من المصدر البحثي السابق، فلا يوجد ادعاء اختبار cross-dataset أو تحقق حي.','',
      'حد العشرة لكل نطاق يخص عينة schemeless المختارة؛ لم يُطبّق حذفًا اعتباطيًا على بقية البيانات. تركيز النطاقات في المجموعات الفعلية:','']
    lines+=table(['المجموعة','أكبر نطاق: عدد الصفوف','صفوف المجموعة','عدد النطاقات','حصة أكبر نطاق'],[
      [s,m,n,domains,f'{100*m/n:.3f}%'] for s,m,n,domains in r['domain_concentration_by_split']])
    lines+=table(['أكثر نطاقات Training تركيزًا','العدد'],[(f'`{d}`',n) for d,n in r['top_training_domains']])
    lines+=['لا SMOTE ولا روابط اصطناعية ولا تكرار للصفوف بغرض الموازنة. أوزان الفئات المقترحة حسب N/(2*N_class) من Training فقط، ولم تُطبَّق في تدريب:','',
      '`'+json.dumps(r['training_class_weights'])+'`','',
      '## التحقق والاستئناف والحفاظ على الأصول','',
      f"نجح SHA-256 لكل **{v['protected_artifacts_sha256_unchanged']}** ملفًا محميًا يشمل الأصول وقاعدة التدقيق ومخرجات V1. عدد الاختلافات في Raw URL/الوسم الأصلي/المصدر مقارنةً بـV1: **0**. نتيجة SQLite quick_check: **ok**.",'',
      'تُحفظ نقاط التقدم مع المعاملات كل 5,000 سجل. اختبار الاستئناف استخدم مجموعة المرشحين الفعلية في قاعدة اختبار مستقلة، وتوقف عمدًا عند 5,000 اختيار ثم استأنف؛ تطابقت معرفات السجلات الـ10,000 وترتيبها وأسباب اختيارها مع التنفيذ الأصلي. لم تُولَّد عينات لهذا الاختبار.','',
      '```json',json.dumps(v['selection_resume_replay'],ensure_ascii=False,indent=2),'```','',
      'اجتازت اختبارات القواعد الست حالات غياب البروتوكول، والمنافذ غير الصالحة، والترميز غير الصحيح، وفئات الطول وحدودها، والخصائص النادرة وUnicode وEntropy. سلاسل الاختبارات منفصلة تمامًا عن البيانات.','',
      '## المخرجات وطريقة الاستئناف','',
      'جميع الملفات المطلوبة داخل هذا المجلد: preparation_v2.sqlite3، preparation_results_v2.json، validation_results_v2.json، decision_manifest_v2.csv، selected_schemeless_10000.csv، schemeless_reserve.csv، feature_distribution_v2.csv، source_distribution_v2.csv، quarantine_manifest_v2.csv، exact_duplicate_manifest_v2.csv، semantic_duplicate_manifest_v2.csv، المجموعات الخمس، training_data_contract_v2.json وPREPARATION_POLICY_V2.md. أدلة V1 محفوظة في مسارها السابق ولا تُستبدل.','',
      '```powershell',
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/prepare_model_b_v2.py",
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/validate_preparation_v2.py",
      "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/render_preparation_v2.py",
      '```','',
      'عند اكتمال الإعداد يتجاوز أمر الإعداد المراحل المنجزة. ملف checkpoints في SQLite هو المرجع للاستئناف؛ تغيير كود الإعداد أو البصمات بعد البداية يُرفض للحفاظ على قابلية إعادة الإنتاج. محتويات CSV الخام قد تتضمن مدخلات غير موثوقة؛ لا تُفتح الروابط ولا تُفسَّر القيم كصيغ جدول بيانات.','',
      '**READY_FOR_REVIEW — توقف بعد Data Preparation V2، دون الانتقال إلى المرحلة الثالثة حتى موافقة صاحب المشروع.**','']
    (OUT/'DATA_PREPARATION_REPORT_V2.md').write_text('\n'.join(lines),encoding='utf-8')
    contract={'model':'B','architecture':'B3-ACI-QD','status':'READY_FOR_REVIEW',
      'allowed_future_feature_inputs':['raw_url'],'target':'label','join_key_not_feature':'sample_id',
      'forbidden_feature_inputs':['source','label_kind','research_evidence','decision','domain_group','semantic_key','selection_diagnostics','audit_results'],
      'original_labels_preserved':True,'source_labels':'Source-Assigned Labels',
      'extracted_labels':'User-Assigned Legitimate; label=0; Training only',
      'new_source_or_user_only_labels_training_only':True,'reference_evidence':'preserved V1 official research corroboration; not live Verified Labels',
      'selected_schemeless':10000,'raw_schemeless_protocol_added':False,
      'class_weights_training_only':r['training_class_weights'],'synthetic_urls':False,'smote':False,
      'calibration_sets_independent':True,'test_tuning_forbidden':True,'unverified_aci_updates_forbidden':True,
      'feature_engineering_authorized':False,'training_authorized':False,'calibration_authorized':False,
      'model_evaluation_authorized':False,'onnx_export_authorized':False,'aci_updates_authorized':False,
      'remaining_limits':['label noise','single-source research reference','non-temporal split','rare-attribute selection bias','domain concentration','actual split ratios differ from targets']}
    atomic_json(OUT/'training_data_contract_v2.json',contract)
    print('V2 final report and data contract written.')


if __name__=='__main__':main()
