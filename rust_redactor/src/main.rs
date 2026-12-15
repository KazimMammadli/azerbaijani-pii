use std::env;
use std::time::Instant;

use gliner::model::input::text::TextInput;
use gliner::model::params::Parameters;
use gliner::model::pipeline::span::SpanMode;
use gliner::model::GLiNER;
use orp::params::RuntimeParameters;

const LABELS: &[&str] = &[
    "given name",
    "surname",
    "patronymic",
    "FIN code",
    "ID card number",
    "passport number",
    "tax identification number",
    "IBAN",
    "bank account number",
    "credit card number",
    "phone number",
    "email address",
    "date of birth",
    "street",
    "building number",
    "city",
    "postal code",
    "vehicle plate number",
];

const SENT_10: &str = "Prezident İlham Əliyev Bakıda nazir Ceyhun Bayramovla görüşdə çıxış edib.";
const PARA_89: &str = "Bu gün Bakı şəhərində keçirilən rəsmi görüşdə Azərbaycan Respublikası Prezidenti İlham Əliyev və xarici işlər naziri Ceyhun Bayramov regional əməkdaşlıq məsələlərini müzakirə ediblər. Tədbirdə iştirak edən mütəxəssis Aydın Quliyev bildirib ki, yeni rəqəmsal infrastruktur layihəsi növbəti rübdə istifadəyə veriləcək. Həmçinin Heydər Əliyev Mərkəzi və Nizami küçəsi ərazisində keçiriləcək mədəniyyət festivalında Üzeyir Hacıbəyovun \"Koroğlu\" operasından fraqmentlər səsləndiriləcək. Mətbuat xidmətinin rəhbəri Leyla Həsənova qeyd edib ki, əlavə məlumat almaq üçün +994 50 512 34 56 nömrəsi və ya info@redaksiya.az elektron ünvanı ilə əlaqə saxlamaq olar. Konfransın sonunda tərəflər birgə protokol imzalayıblar.";

fn bench(model: &GLiNER<SpanMode>, text: &str, n_warm: usize, n_runs: usize) -> (f64, f64, usize) {
    let mut last_n = 0usize;
    for _ in 0..n_warm {
        let inp = TextInput::from_str(&[text], LABELS).expect("input");
        let out = model.inference(inp).expect("inference");
        last_n = out.spans.first().map(|v| v.len()).unwrap_or(0);
    }
    let mut times = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        let t0 = Instant::now();
        let inp = TextInput::from_str(&[text], LABELS).expect("input");
        let out = model.inference(inp).expect("inference");
        last_n = out.spans.first().map(|v| v.len()).unwrap_or(0);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    let p95 = times[((times.len() - 1) as f64 * 0.95) as usize];
    (med, p95, last_n)
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = env::args().collect();
    let tok_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("models/final/az-pii-gliner-v5-onnx/tokenizer.json");
    let onnx_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("models/final/az-pii-gliner-v5-onnx/model.onnx");

    let params = Parameters::default().with_threshold(0.4);
    let rparams = RuntimeParameters::default();
    let t_load = Instant::now();
    let model = GLiNER::<SpanMode>::new(params, rparams, tok_path, onnx_path)?;
    println!(
        "Loaded {} in {:.1} ms",
        onnx_path,
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    let (m10, p10, n10) = bench(&model, SENT_10, 2, 10);
    println!("Rust GLiNER ONNX 10w: med={m10:.1} ms, p95={p10:.1} ms, spans={n10}");

    let (m89, p89, n89) = bench(&model, PARA_89, 1, 5);
    println!("Rust GLiNER ONNX 89w: med={m89:.1} ms, p95={p89:.1} ms, spans={n89}");

    // Show detected spans on 10w sentence
    let inp = TextInput::from_str(&[SENT_10], LABELS)?;
    let out = model.inference(inp)?;
    if let Some(spans) = out.spans.first() {
        for sp in spans {
            println!("  [{:.2}] {} => {:?}", sp.probability(), sp.class(), sp.text());
        }
    }
    Ok(())
}
