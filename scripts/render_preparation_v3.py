"""Measured V2/V3 comparison; no fitted feature or model results."""
import json
from prepare_model_b_v3 import ROOT,OUT,FEATURES,SPLITS,RATIOS,atomic_json,hashfile


def table(headers,rows):
    out=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    for row in rows:
        out.append('| '+' | '.join(f'{x:,}' if isinstance(x,int) else str(x).replace('|','\\|') for x in row)+' |')
    return out+['']


def main():
    r=json.loads((OUT/'preparation_results_v3.json').read_text())
    v=json.loads((OUT/'validation_results_v3.json').read_text())
    schema=json.loads((OUT/'stratification_schema.json').read_text())
    assert r['status']==v['status']=='READY_FOR_REVIEW'
    classes={(s,y):n for s,y,n in r['v3_classes']}
    oldclasses={(s,y):n for s,y,n in r['v2_classes']}
    lines=['# DATA_PREPARATION_REPORT_V3 — PhishGuard B3-ACI-QD / Model B','',
      '**READY_FOR_REVIEW — إعادة التقسيم فقط، دون تدريب أو إعادة Feature Engineering.**','',
      f"وقت التحقق UTC: {v['validated_utc']}",'',
      '## النتيجة وسياسة الاعتماد','',
      'حُفظت جميع العينات المقبولة في V2: **790,103** رابطًا؛ **417,522 Legitimate=0** و**372,581 Phishing=1**. لم تُضف أو تُحذف أي عينة، ولم يتغير Raw URL أو التصنيف أو المصدر أو التصنيف الأصلي. لم يُعد Data Audit أو التنظيف أو الجمع. لم تُستخدم DNS أو Google Safe Browsing أو VirusTotal ولم تُزر الروابط.','',
      'وفق القرار النهائي لصاحب المشروع، أصبحت Source-Assigned Labels وUser-Assigned Legitimate مؤهلة لجميع المجموعات الخمس؛ لا يُشترط توثيق مصدر بحثي رسمي. تُحفظ مستويات الثقة والمصدر كبيانات وصفية للتقييم المنفصل وليست خصائص تدريبية. هذا الإذن لا يجعل الوسوم تحققًا أمنيًا مستقلًا ولا يجيز تحديثات ACI غير المتحقق منها.','',
      '## مقارنة النسب والفئات مع V2','']
    rows=[]
    for i,name in enumerate(SPLITS):
        d=r['split_ratios'][i];old=sum(oldclasses.get((name,y),0) for y in (0,1))
        rows.append([name,old,f'{100*old/790103:.4f}%',d['rows'],f'{100*RATIOS[i]:.0f}%',f"{100*d['actual_ratio']:.4f}%",f"{d['deviation_rows']:+.1f}",f"{d['deviation_percentage_points']:+.4f}",classes[i,0],classes[i,1]])
    lines+=table(['المجموعة','صفوف V2','نسبة V2','صفوف V3','الهدف','نسبة V3','فرق الصفوف عن الهدف الكسري','فرق نقاط مئوية','V3 label 0','V3 label 1'],rows)
    lines+=['الأهداف الكسرية هي 474,061.8 للتدريب و79,010.3 لكل مجموعة أخرى؛ لا يمكن تمثيلها حرفيًا بأعداد صحيحة. المقصود بالتوازن الحفاظ على النسبة الأصلية للفئتين قدر الإمكان، وليس فرض 50/50 أو إعادة أخذ عينات.','']
    lines+=table(['المجموعة','V2 label 0','V2 label 1','V3 نسبة Phishing'],[[s,oldclasses[s,0],oldclasses[s,1],f'{100*classes[i,1]/sum(classes[i,y] for y in (0,1)):.4f}%'] for i,s in enumerate(SPLITS)])
    lines+=['## منع التسرب وخوارزمية التقسيم','',
      f"استُخدمت **{schema['groups']:,} مجموعة نطاقية غير قابلة للتجزئة** من V2. تُعاد الاستفادة من PSL المجمدة ومفاتيح eTLD+1 المحفوظة دون تنزيل أو إعادة تحليل الروابط. التقسيم على ICANN eTLD+1 أكثر تحفظًا من PRIVATE eTLD+1: جميع مستأجري مزود مشترك يبقون معًا. تُجمع عناوين IPv4/IPv6 حسب العنوان المحفوظ. تم التحقق من أن كل registered_domain وicann_domain وsemantic_key يقع داخل مجموعة واحدة.",'',
      'بُنيت متجهات عدّ على مستوى النطاق: الحجم، الفئة، المصدر، المصدر×الفئة، مستوى الثقة، كل خاصية تشخيصية، والخاصية×الفئة. هذه إحصاءات لتقسيم العينة فقط وليست Feature Engineering أو Fit؛ لا تُدخل إلى النموذج. جرى ترتيب المجموعات تنازليًا وفق أكبر حصة لها من أي فئة إحصائية، ثم الحجم، ثم SHA-256 ببذرة ثابتة لكسر التعادل.','',
      'التخصيص جشع وفق أقل زيادة في مجموع مربعات الانحراف الموزون عن الأهداف، ثم مروران ثابتان لتحسين التخصيص بنقل نطاق كامل. لا ادعاء بالأمثلية العالمية ولا استخدام لأداء Testing أو أي نموذج. الوزن لكل بعد هو وزن العائلة / عدد أبعادها غير الصفرية / max(إجمالي البعد،20)². الأوزان المعلنة: الحجم=20، الفئات=10، المصدر=3، المصدر×الفئة=3، الثقة=1، الخصائص=3، الخصائص×الفئة=3. الحد 20 يحد من هيمنة خاصية شديدة الندرة، ولا يحذفها.','',
      'نقاط تقدم SQLite كل 5,000 مجموعة؛ حفظ الاستيراد والتجميع العددي والتخصيص والتصدير مستقلًا. نجحت مقارنة التنفيذ المتصل بالاستئناف في المرور الأول ومرور التحسين، واختبار الإعادة الحتمية، باستخدام عدادات 2,048 نطاقًا حقيقيًا. انحرافات النسب ناتجة عن قيد النطاقات والموازنة متعددة الأبعاد والخوارزمية التقريبية؛ ليست حدًا رياضيًا أدنى مثبتًا.','',
      '## توزيع الخصائص حسب الفئة','',
      'كل خلية أدناه تعرض **عدد label 0 / عدد label 1**. الأعلام من V2 دون إعادة احتساب: long_url يعني طولًا ≥200 محرف، high_entropy يعني Shannon ≥4.5 bits/character؛ تفاصيل بقية الأعلام محفوظة في scripts/prepare_model_b_v2.py. لا تُضاف بروتوكولات إلى الـ10,000 رابط دون بروتوكول.','',
      '### V3','']
    for key in ('features','v2_features'):
        if key=='v2_features':lines+=['### V2 للمقارنة','']
        rows=[]
        for name in FEATURES:
            d={(s,y):n for s,y,n in r[key][name]}
            rows.append([name]+[f"{d.get((i if key=='features' else s,0),0):,} / {d.get((i if key=='features' else s,1),0):,}" for i,s in enumerate(SPLITS)])
        lines+=table(['الخاصية']+SPLITS,rows)
    http={(s,y):n for s,y,n in r['features']['http']}
    missing={(s,y):n for s,y,n in r['features']['missing_scheme']}
    lines+=['### أثر تصحيح سياسة التقسيم','',
      f"أصبح HTTP السليم موجودًا في جميع المجموعات: Sigmoid Calibration={http[2,0]:,}، Mondrian Conformal Calibration={http[3,0]:,}، Testing={http[4,0]:,}. بذلك زال نقص غياب HTTP السليم من المجموعات المرجعية الذي كان في V2، دون إنشاء عينات جديدة.",'',
      'توزيع الروابط المقبولة دون بروتوكول بالترتيب Training / Validation / Sigmoid / Mondrian / Testing: '+
      ' / '.join(f'{missing[i,0]:,}' for i in range(5))+'. المجموع 10,000، وجميعها label=0 كما في V2؛ لا يوجد تصيد دون بروتوكول.','']
    lines+=['## توزيع المصادر ومستويات الثقة','',
      'المصفوفة التالية أعداد المصدر في V3. التوزيعات المفصلة حسب الفئة وV2 محفوظة في preparation_results_v3.json وملفات *_distribution.json.','']
    sources=sorted({s for _,s,_,_ in r['sources']})
    lines+=table(['المصدر']+SPLITS,[[source]+[sum(n for s,x,y,n in r['sources'] if s==i and x==source) for i in range(5)] for source in sources])
    lines+=['### المصادر في V2 للمقارنة','']
    lines+=table(['المصدر']+SPLITS,[[source]+[sum(n for s,x,y,n in r['v2_sources'] if s==name and x==source) for name in SPLITS] for source in sources])
    trusts=sorted({t for _,t,_,_ in r['trust']})
    for key,title in [('v2_trust','V2'),('trust','V3')]:
        lines+=['### مستويات الثقة — '+title,'']
        lines+=table(['مستوى الثقة']+SPLITS,[[trust]+[sum(n for s,t,y,n in r[key] if s==(i if key=='trust' else name) and t==trust) for i,name in enumerate(SPLITS)] for trust in trusts])
    lines+=['RESEARCH_CORROBORATED_EXISTING يعني دليل المطابقة البحثية السابق فقط؛ SOURCE_ASSIGNED_NO_INDEPENDENT_VERIFICATION يعني وسم المصدر بلا تحقق مستقل؛ USER_ASSIGNED_NO_INDEPENDENT_VERIFICATION يعني قرار المستخدم السابق Legitimate=0. لم تُجر مطابقة بحثية جديدة أو تحقق حي.','',
      '## القيود التي لا يعالجها إعادة التقسيم','',
      '- لا توجد أي عينة Phishing دون بروتوكول؛ التقسيم لا يعالج هذا النقص ولا يجعل غياب البروتوكول دليل سلامة.',
      '- لا يمكن توزيع خاصية موجودة في أقل من خمسة نطاقات على جميع المجموعات مع الحفاظ على استقلال النطاقات. ندرة IPv6 وUnicode تبقى قيدًا حقيقيًا.',
      '- التوازن حسب المصادر لا يلغي Source Bias وDataset Bias: بعض المصادر أحادية الفئة، وقد ترتبط أنماط الروابط بالوسم. كما يبقى تحيز اختيار الـ10,000 رابط دون بروتوكول في V2.',
      '- جميع الوسوم المحتفظ بها قد تحتوي Label Noise؛ عدم وجود دليل بحثي مسموح وفق القرار الحالي لكنه لا يرفع الثقة الأمنية تلقائيًا.',
      '- تواريخ المصادر الخام محفوظة، لكن لا توجد سياسة موثقة لتواريخ تحقق/رصد موثوقة ومتجانسة لكل العينة؛ التقسيم نطاقي وليس زمنيًا، ولا يجوز ادعاء تعميم زمني.',
      '- هذه إعادة تصميم للتقسيم قبل التدريب، وليست نتيجة تقييم مستقل للنموذج؛ تُثبَّت Testing ومجموعتا المعايرة من هذه النسخة للمراحل اللاحقة.','']
    scarce=[]
    for name,total,groups in zip(schema['columns'],schema['totals'],schema['available_groups_per_stratum']):
        if name.startswith('attribute:') or name.startswith('attribute_class:'):
            if groups<5:scarce.append([name,total,groups,'غير متوفر' if total==0 else 'لا يمكن تغطية خمس مجموعات'])
    lines+=table(['الفئة التشخيصية','عدد الروابط','نطاقات مستقلة متاحة','القيد'],scarce)
    lines+=['### تركّز النطاقات الفعلي','']
    lines+=table(['المجموعة','عدد النطاقات','حجم أكبر نطاق'],[[SPLITS[i],n,m] for i,n,m in r['domain_concentration']])
    # Domain names remain code-formatted, never active links.
    lines+=table(['مفتاح النطاق','المجموعة','عدد الروابط'],[['`'+d+'`',SPLITS[i],n] for d,i,n in r['top_domains']])
    lines+=['## نتائج التحقق','',
      f"- مقارنة جميع أعمدة سجلات V2 في الاتجاهين: صفر فروق، لجميع {v['accepted_population_rows']:,} عينة.",
      '- التكرار حسب sample_id وRaw URL والمفتاح الدلالي: صفر مجموعات مكررة.',
      '- التداخل حسب الرابط والمفتاح الدلالي وdomain_group وregistered_domain وicann_domain: صفر.',
      '- مجموعتا Sigmoid Calibration وMondrian Conformal Calibration مستقلتان في العينات والنطاقات، وكل مجموعة تحتوي الفئتين.',
      '- فُحص كل صف في ملفات CSV مع قاعدة V3، بما فيه Raw URL والتصنيف والترتيب؛ وفُحصت جميع صفوف metadata.',
      f"- بقيت بصمات {v['protected_file_hashes_unchanged']:,} ملفًا محميًا كما هي، بما يشمل الأصول وV2 وStage 3 السابقة.",
      '- نجحت SQLite quick_check واختبارات الاستئناف والحتمية.','',
      '## ملفات التسليم وحدود الاستخدام','',
      'ملفات training.csv وvalidation.csv وsigmoid_calibration.csv وmondrian_conformal_calibration.csv وtesting.csv تتضمن sample_id,raw_url,label فقط. sample_id مفتاح ربط وليس خاصية، وlabel هدف وليس خاصية. sample_metadata_v3.csv وpreparation_v3.sqlite3 يحفظان المصدر والثقة والأعلام والمفاتيح والتقسيم السابق. run_config_v3.json وinput_manifest_v3.json وoutput_manifest_v3.json وvalidation_results_v3.json وpreparation_results_v3.json توثق الإعدادات والبصمات والنتائج.','',
      'لم تتغير مخرجات V2 أو Stage 3. **يُمنع استخدام مصفوفات Stage 3 القديمة لتدريب V3 أو إعادة توزيع صفوفها فقط**: التدريب القديم يتداخل مع المجموعات المرجعية الجديدة، ولذلك يلزم Fit جديد للقواميس والتحجيم على Training V3 وحده بعد الموافقة. لم يبدأ ذلك الآن. لا تغيير في معمارية B3-ACI-QD ولا تدريب Linear SVM.','',
      '**READY_FOR_REVIEW — انتظار موافقة صاحب المشروع قبل إعادة Feature Engineering أو التدريب.**','']
    logs=[json.loads(line) for line in (OUT/'resource_usage_v3.jsonl').read_text().splitlines()]
    resources={'max_sampled_process_rss_bytes':max(x['rss_bytes'] for x in logs),
      'min_sampled_available_ram_bytes':min(x['available_ram_bytes'] for x in logs),
      'min_sampled_disk_free_bytes':min(x['disk_free_bytes'] for x in logs),
      'scope':'sampled observations, not a continuous peak measurement'}
    r['resource_measurements']=resources;atomic_json(OUT/'preparation_results_v3.json',r)
    lines[-2:-2]=['## الموارد والملفات','',
      f"أعلى RSS مرصود للعملية: {resources['max_sampled_process_rss_bytes']/1024**2:.1f} MiB؛ أقل RAM متاحة مرصودة: {resources['min_sampled_available_ram_bytes']/1024**3:.2f} GiB؛ أقل مساحة قرص متاحة مرصودة: {resources['min_sampled_disk_free_bytes']/1024**3:.2f} GiB. هذه قراءات عند نقاط تقدم وليست قياسًا مستمرًا للذروة. جرى نسخ وقراءة السجلات بتدفق SQLite/CSV، ومتجهات النطاقات عددية صغيرة ولا تمثل مصفوفة خصائص تدريبية.",'']
    (OUT/'DATA_PREPARATION_REPORT_V3.md').write_text('\n'.join(lines),encoding='utf-8')
    paths=[p for p in OUT.iterdir() if p.is_file() and p.name!='output_manifest_v3.json' and not p.name.endswith(('-wal','-shm'))]
    atomic_json(OUT/'output_manifest_v3.json',{'files':{p.name:{'sha256':hashfile(p),'bytes':p.stat().st_size} for p in sorted(paths)},
      'scripts':{name:hashfile(ROOT/'scripts'/name) for name in ('prepare_model_b_v3.py','validate_preparation_v3.py','render_preparation_v3.py')}})
    print('DATA_PREPARATION_REPORT_V3.md written; READY_FOR_REVIEW',flush=True)


if __name__=='__main__':main()
