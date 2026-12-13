"""Render the requested Stage 2 report from measured, persisted outputs."""
import json
from pathlib import Path
from preparation_rules import SPLITS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/data_preparation/model_b'


def table(headers,rows):
    lines=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    for row in rows:
        lines.append('| '+' | '.join(f'{x:,}' if isinstance(x,int) else str(x).replace('|','\\|') for x in row)+' |')
    return lines+['']


def main():
    r=json.loads((OUT/'preparation_results.json').read_text(encoding='utf-8'))
    (OUT/'training_data_contract.json').write_text(json.dumps({
        'model':'B','architecture':'B3-ACI-QD','allowed_feature_inputs':['raw_url'],
        'target':'label','join_key_not_feature':'sample_id',
        'all_source_audit_domain_decision_metadata_forbidden_as_features':True,
        'class_weight_scope':'Training only','proposed_class_weights':r['training_only_class_weights'],
        'oversampling':False,'synthetic_urls':False,'temporal_evaluation_supported':False,
        'label_evidence':'official research dataset exact match; not live safety verification',
        'feature_fitting_authorized':False,'training_authorized':False,
        'calibration_datasets_disjoint':True,'test_tuning_forbidden':True,
        'unresolved_biases':['single verified dataset','no legitimate HTTP support','no trusted collection timestamps']
    },ensure_ascii=False,indent=2),encoding='utf-8')
    dispositions=dict(r['dispositions'])
    accepted=dispositions.get('ACCEPTED',0)
    excluded=dispositions.get('EXCLUDED',0)
    quarantined=dispositions.get('QUARANTINED',0)
    lines=['# DATA_PREPARATION_REPORT — PhishGuard B3-ACI-QD / Model B','',
        f"وقت النتائج (UTC): `{r['created_utc']}`. الحالة: **{r['status']}**.",'',
        '## نطاق التنفيذ وموافقة الاعتماد','',
        'نُفذت المرحلة الثانية فقط اعتمادًا على audit.sqlite3 ونتائج التدقيق السابق، دون إعادة Data Audit الكامل. قُرئت ملفات CSV الأصلية مرة إضافية للحصول على metadata لم تحتفظ بها قاعدة التدقيق (المصدر والوسم الأصلي والتواريخ وحالات الاعتماد)، مع مطابقة Raw URL وlabel ومرجع الصف مع التدقيق. لم تُفتح روابط العينات ولم يُطلب DNS لها، ولم تُضف عينات من المصدر الخارجي إلى بيانات المشروع. الاتصال الخارجي اقتصر على توثيق المصادر ونسخ الأدلة الرسمية وPSL.','',
        'وافق المستخدم صراحة على كفاية مطابقة المصدر البحثي الرسمي للاعتماد الأكاديمي. لذلك تُقبل الوسوم المطابقة صفًا بصف للمصدر الرسمي وفق السياسة الموثقة، ولا توصف بأنها تحقق أمني حي. لا تُستخدم بيانات غير متحقق منها لتحديث ACI أو أي نموذج. المعمارية B3-ACI-QD لم تتغير، ولم يبدأ Feature Engineering أو التدريب. لا توجد ملفات Model A في قائمة المشروع الأولية، ولم يُحذف أو يُستبدل أي نموذج.','',
        '## النتيجة الفعلية','',
        f"من **{r['input_records']:,} سجلًا**: المقبول **{accepted:,}**، والمستبعد من الاستخدام لكونه نسخة مؤهلة مكررة **{excluded:,}**، والمعزول **{quarantined:,}**. مجموع الفئات الثلاث يساوي عدد السجلات الأصلية. كل النسخ تبقى في قاعدة الإعداد لأغراض التتبع؛ الاستبعاد لا يعني حذف الأصول.",'']
    lines+=table(['الحالة','العدد'],r['dispositions'])
    lines+=['الملفات: file_id=0 لملف PhishGuard_Phishing_enriched_468253.csv، و1 للمخزون combined_candidate_inventory_1004229.csv، و2 للمرشحين original_extracted_candidates.csv.','']
    lines+=table(['file_id','الحالة','العدد'],r['file_dispositions'])
    lines+=['## سياسة الاعتماد ودليل المصدر الرسمي','',
        'تم الحصول على الأرشيف الرسمي لـ [PhiUSIIL من UCI 967](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset). الترميز الأصلي هو 1 للسليم و0 للتصيد، ويُقارن بعد التحويل `project_label = 1 - upstream_label` بوسم المشروع الموجود؛ لا تُعدَّل الوسوم المحلية لتوافق المصدر. إذا اختلفت تُعزل. يُشترط أيضًا أن يكون المصدر المحلي PhiUSIIL أو UCI_PhiUSIIL، ولا يُقبل اسم المصدر دون تطابق حرفي.','',
        f"عدد صفوف النسخة المرجعية المقروءة: **{r['upstream_rows']:,}**. عدد روابطها ذات أكثر من تصنيف: **{r['upstream_conflict_urls']:,}**. SHA-256 للأرشيف: `{r['upstream_sha256']}`. ملف accepted_provenance.csv يربط كل سجل مقبول برقم صف المصدر ووسمه الأصلي، وتُحفظ قيم المصدر القديم كما هي.",'',
        'فحص التطابق التالي يشمل جميع المصادر كدليل تشخيصي؛ تطابق رابط من مصدر آخر مع UCI لا يعني اعتماد نسبه للمصدر المعلن. الأولوية لقواعد العزل موثقة في PREPARATION_POLICY.md، وتبقى نتائج الأدلة مستقلة عن قرار القبول.','']
    lines+=table(['المصدر المحلي','الوسم المحلي','حالة المطابقة الرسمية','العدد'],r['evidence_by_source'])
    lines+=['توجد مراجعة وروابط توثيق لبقية المصادر في [SOURCE_EVIDENCE_REVIEW.md](SOURCE_EVIDENCE_REVIEW.md). لم تُجر مطابقة صفية كاملة لتلك المصادر في هذا التشغيل؛ بقاؤها معزولة لا يعني أن وسومها كاذبة. No Known Match ليس دليلًا على سلامة رابط.','',
        '## توحيد الأعمدة والحفاظ على الأصل','',
        'قاعدة preparation.sqlite3 تفصل بين samples وupstream وdecisions وcheckpoint. raw_url محفوظ حرفيًا؛ original_label هو وسم CSV المحلي؛ original_source_label يحفظ النص المصدرّي إن توفر؛ source_name/source_family يحفظان النسب. original_metadata_json يحتفظ بالأعمدة القديمة دون إعادة تفسير قرارات NO السابقة. قرار الاعتماد الجديد وأدلته في جدول منفصل. source_date_raw يبقى نصًا أصليًا، ولا يُعد وقت جمع موثوقًا بمجرد قابليته للتحليل.','',
        'ملفات المجموعات الخمس تحتوي فقط sample_id وraw_url وlabel. sample_id مفتاح ربط لا خاصية تدريبية. أعمدة المصدر والتدقيق والقرارات والنطاقات والأزمنة لا تدخل خصائص النموذج. مفاتيح semantic/domain أُنشئت لضبط الإعداد والتسرب فقط، وليست تنفيذًا لمرحلة الخصائص.','',
        '## التكرار الحرفي والدلالي والتعارض','']
    lines+=table(['المقياس','القيمة'],[
        ('مجموعات التكرار الحرفي',r['raw_duplicate_groups']),('الصفوف الزائدة حرفيًا',r['raw_duplicate_excess']),
        ('مجموعات المفتاح الدلالي المحافظ المتكررة',r['semantic_duplicate_groups']),('الصفوف الزائدة وفق المفتاح المحافظ',r['semantic_duplicate_excess']),
        ('مجموعات تضم صيغ Raw URL مختلفة',r['semantic_multiple_raw_groups']),('مجموعات تعارض 0/1 دلاليًا',r['semantic_conflict_groups']),
        ('صفوف متأثرة بالتعارض الدلالي',r['semantic_conflict_rows'])])
    lines+=['المفتاح المحافظ يوحّد حالة حروف البروتوكول والمضيف، وIDNA غير الفاقد، وتمثيل IP، والمنفذ الافتراضي، والمسار المطلق الفارغ مقابل /. لا يدمج HTTP/HTTPS، ولا يغير حالة المسار أو Query أو ترتيبها أو ترميزها أو Fragment. لا يدّعي إثبات تكافؤ الصفحات عن بعد. جميع أعضاء مجموعة متعارضة محجوزون؛ لا تُحل التعارضات بأغلبية الأصوات.','',
        'جدول raw_groups وفهرس exact_duplicate_manifest يوثقان النسخ الحرفية، وجدول semantic_groups وفهرس semantic_duplicate_manifest يوثقان التجميع المحافظ. الإزالة من مجموعات الاستخدام تتم بين الصفوف المؤهلة فقط؛ السجل غير المتحقق منه لا يرث اعتماد نسخة أخرى. قد يتداخل عدد التكرار الحرفي مع الدلالي؛ لا يُجمع الرقمان.','',
        '## أسباب العزل والاستبعاد','',
        'الجدول التالي يعرض سبب القرار الأساسي وفق أولوية ثابتة، لذلك لا يتكرر السجل في المجموع. الأدلة الثانوية لا تُفقد: audit_syntax_issues وscheme_status وdomain_status وحالة المصدر ومجموعات التعارض محفوظة جميعًا في القاعدة.','']
    lines+=table(['الحالة','السبب الأساسي','العدد'],r['primary_reasons'])
    lines+=['تظل **18,138** عينة في original_extracted_candidates.csv معزولة بالكامل، حتى عند وجود تطابق عرضي مع مصدر رسمي.','',
        '## الروابط دون بروتوكول وحساب النطاق','']
    lines+=table(['حالة البروتوكول','العدد'],r['scheme_status_counts'])
    lines+=['الـ593,657 رابطًا دون بروتوكول صريح لم يُضف لها أي بروتوكول ولم تتغير Raw URL. استُخدم تحليل authority تشخيصي فقط لاستخراج نطاق عند الإمكان، وبقي وسم البروتوكول مفقودًا. لا تدخل ملفات الاستخدام؛ قد يكون سبب قرارها الأساسي تعارضًا أعلى أولوية بدل MISSING_EXPLICIT_SCHEME.','']
    lines+=table(['حالة البروتوكول','نتيجة النطاق','العدد'],r['domain_status_counts'])
    lines+=['استُخدمت [Public Suffix List الرسمية](https://publicsuffix.org/list/) بقواعد exact وwildcard وexception، مع ICANN وPRIVATE. الإصدار والبصمة مثبتان؛ لا تُستبدل القائمة أثناء التشغيل.','',*('`'+s+'`  ' for s in r['psl_version']),'',
        'registered_domain يمثل eTLD+1 مع PRIVATE؛ icann_domain يحفظ نطاق التسجيل حسب ICANN. وحدة التقسيم أوسع وتستخدم icann_domain لمنع عبور نطاقات المنصة الأصلية بين المجموعات. IP له مجموعة عنوان مستقل. المضيف غير المعروف أو suffix مجرد أو IDNA فاقد لا يُقبل. لم يُستخدم اقتطاع آخر جزأين من اسم النطاق.','',
        '## التقسيم الخماسي والتوقيت','',
        'نسب الاستهداف 60/10/10/10/10، عبر SHA-256 ثابت لمجموعة النطاق والـseed المعلن في run_config.json. لا تدخل الوسوم أو المصدر في اختيار المجموعة، ولا تُبحث seeds بديلة لتحسين النتيجة. معيار توفر تشغيلي: 100 سجل على الأقل من كل فئة في كل مجموعة؛ ليس ضمانًا للدقة أو Conformal coverage.','']
    counts={(s,l):n for s,l,n in r['split_counts']};domains=dict(r['split_domains'])
    splitrows=[]
    for s in SPLITS:
        n0,n1=counts.get((s,'0'),0),counts.get((s,'1'),0)
        splitrows.append([s,n0,n1,n0+n1,domains.get(s,0),f'{100*(n0+n1)/accepted:.3f}%' if accepted else 'N/A'])
    lines+=table(['المجموعة','Legitimate=0','Phishing=1','الإجمالي','مجموعات النطاق','% من المقبول'],splitrows)
    lines += [f"اجتياز حد توفر الفئتين: **{r['split_gate']['passed']}**. تواريخ الجمع المتحقق منها: **{r['trusted_date_rows']:,}**. سجلات مقبولة ذات حقل تاريخ محلي غير فارغ: **{r['accepted_raw_date_nonempty']:,}**.",'',
        '**التقسيم المنجز غير زمني.** ملف UCI الرسمي لا يزود تاريخ جمع لكل URL؛ لم يُعتبر تاريخ نشره أو تنزيله تاريخًا للعينة. لا يمكن ادعاء منع التسرب الزمني أو قياس أداء المستقبل بهذه البيانات. الفصل حسب النطاق منفذ، والتواريخ الأصلية محفوظة للمراجعة فقط.','',
        'Sigmoid Calibration وMondrian Conformal Calibration مستقلتان فعليًا، ولكل منهما ملف منفصل. Testing محجوز ولا يوجد ضبط أو تدريب أو حساب أداء عليه. تبقى ACI وQD خارج نطاق المرحلة الثانية.','',
        '## اختبارات عدم التداخل','']
    lines+=table(['المفتاح','عدد القيم العابرة لأكثر من مجموعة'],r['cross_split_overlap'].items())
    lines+=['تعني القيم صفر عدم وجود تداخل بهذا التعريف في المجموعات الفعلية؛ لا تعني إزالة كل أنواع التحيز أو التسرب الزمني. لا تستخدم نفس السجلات في المعايرتين.','',
        '## Source Bias وDataset Bias وعدم توازن الفئات','']
    lines+=table(['عائلة المصدر المقبولة','الفئة','العدد'],r['accepted_source_counts'])
    lines+=table(['البروتوكول في المقبول','الفئة','العدد'],r['accepted_scheme_counts'])
    protocol_counts={(p,l):n for p,l,n in r['accepted_scheme_counts']}
    if protocol_counts.get(('http','0'),0)==0:
        lines+=['**فجوة تحيز غير محلولة:** لا توجد عينة HTTP من الفئة Legitimate بين المقبول، بينما توجد عينات تصيد HTTP. قد يتعلم النموذج البروتوكول كإشارة مصدر بدل الخبث. أوزان الفئات لا تصلح غياب هذه الخانة، ولا يجيز ذلك اختلاق روابط HTTP أو تعديل البروتوكول. يلزم لاحقًا توثيق عينات HTTP سليمة من البيانات المعزولة أو مصدر بحثي مناسب قبل ادعاء التعميم. لم تُمحَ هذه الفجوة ولم تُخفَ بتغيير الاختبار.','']
    lines+=['حُصر الاعتماد الحالي في مصدر بحثي يضم الفئتين، بدل خلط مصادر غير موثقة أحادية الفئة. لا تزال البيانات المقبولة عينة مشتقة من PhiUSIIL وليست المصدر الكامل؛ عملية الانتقاء السابقة قد تحمل انحيازًا. لا يوجد تقييم cross-dataset، ولم تُدع معالجة شاملة لـDataset Bias. اختلاف توزيع HTTP/HTTPS بين الفئتين مؤشر يجب أخذه بالحسبان في تقييم لاحق، لا مبرر لابتكار أمثلة أو تعديل الاختبار.','',
        'لا يمكن حساب أداء مصدر خارجي أو إزالة تحيزه بمجرد حذف عمود المصدر. المصدر والتدقيق ممنوعان كخصائص، مع ضرورة تقييم مستقبلي على مصدر مستقل موثق يضم الفئتين قبل ادعاءات التعميم.','',
        'لم تُولد بيانات ولم تُضاعف الصفوف ولم تُستخدم SMOTE. أوزان الفئات المقترحة للتدريب فقط N/(2*N_class)، محسوبة من Training دون معايرة أو اختبار؛ هي إعداد محفوظ لا تدريب منفذ:','',
        '`'+json.dumps(r['training_only_class_weights'],ensure_ascii=False)+'`','',
        'تُترك Validation والمعايرتان وTesting على توزيعاتها الفعلية. لا توجد نسب دقة أو مقاييس نموذج لأن التدريب لم يبدأ.','',
        '## الاستئناف والتحقق ومخرجات التسليم','',
        'نقاط التقدم داخل جدول checkpoint وفي progress.json. تُحفظ الصفوف والنقطة في معاملة واحدة كل 5,000 صف. الأمر نفسه يستأنف العمل ويتجاوز الاستيراد المكتمل. عند اكتمال التشغيل تصبح إعادة الأمر عملية تحقق من الحالة دون إعادة العمل. تغيير سياسة القبول أو PSL أو بصمة التدقيق يتطلب تشغيلًا جديدًا محفوظًا، لا الكتابة فوق نتائج هذا التشغيل.','',
        '```powershell',
        "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/prepare_model_b.py",
        "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/validate_preparation.py",
        "& 'C:\\Users\\gbnjn\\AppData\\Local\\Python\\bin\\python.exe' scripts/render_preparation_report.py",
        '```','',
        '- preparation.sqlite3: السجلات الخام والـmetadata والأدلة والقرارات ونقاط التقدم.',
        '- decision_manifest.csv: القرار والسبب والمجموعة لكل سجل.',
        '- accepted_provenance.csv: مرجع UCI ووسم المصدر لكل سجل مقبول.',
        '- exact_duplicate_manifest.csv وsemantic_duplicate_manifest.csv: نسب مجموعات التكرار.',
        '- training.csv وvalidation.csv وsigmoid_calibration.csv وmondrian_conformal_calibration.csv وtesting.csv: مجموعات منفصلة عند اجتياز بوابة توفر الفئتين.',
        '- preparation_results.json وvalidation_results.json وrun_config.json وevidence_manifest.json: النتائج والبصمات وسياسة التشغيل.',
        '- PREPARATION_POLICY.md وSOURCE_EVIDENCE_REVIEW.md: سياسة القرار وحدود الأدلة.',
        '- training_data_contract.json: فصل المدخلات عن metadata وأوزان التدريب وحدود الأدلة والتحيزات غير المحلولة.',
        '- evidence/: نسخة PSL والأرشيف الرسمي الكامل؛ الملفات .partial ليست أدلة ولا تُقرأ في الإعداد.','']
    vp=OUT/'validation_results.json'
    if vp.exists():
        v=json.loads(vp.read_text(encoding='utf-8'))
        lines+=['التحقق النهائي المقاس:','', '```json',json.dumps(v,ensure_ascii=False,indent=2),'```','']
    lines+=['**توقف التنفيذ بعد المرحلة الثانية. لا انتقال إلى Feature Engineering أو تدريب أي نموذج دون موافقة المستخدم.**','']
    (OUT/'DATA_PREPARATION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('DATA_PREPARATION_REPORT.md written from measured results.')


if __name__=='__main__':main()
