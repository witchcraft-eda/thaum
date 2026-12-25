use std::fs;

pub struct Prefix {
    pub name: String,
    pub symbol: String,
    pub exponent: i8,
    pub code_symbol: String,
}

impl Prefix {
    pub fn factor(&self) -> f64 {
        format!("1e{}", self.exponent).parse().unwrap()
    }
}

#[derive(Clone)]
pub struct Unit {
    pub name: String,
    pub symbol: String,
    pub code_symbol: String,
    pub quantity: String,
    pub dimension: String,
    pub scale: f64,
    pub exact: (u128, u128, i16, i16),
    pub exact_offset: Option<(u128, u128, i16, i16)>,
    pub prefixable: bool,
    pub offset: Option<f64>,
    pub name_aliases: Vec<String>,
    pub symbol_aliases: Vec<String>,
}

pub fn prefixes() -> Vec<Prefix> {
    let prefixes: Vec<_> = records("data/si_prefixes.csv")
        .into_iter()
        .map(|[name, symbol, exponent, code_symbol]| Prefix {
            name,
            symbol,
            exponent: exponent.parse().unwrap(),
            code_symbol,
        })
        .collect();
    assert_eq!(prefixes.len(), 24);
    prefixes
}

pub fn units(path: &str) -> Vec<Unit> {
    records(path)
        .into_iter()
        .map(
            |[
                name,
                symbol,
                code_symbol,
                quantity,
                dimension,
                scale,
                prefixable,
                offset,
                names,
                symbols,
            ]| Unit {
                name,
                symbol,
                code_symbol,
                quantity,
                dimension,
                exact: exact_definition(&scale),
                exact_offset: (offset != "-").then(|| exact_definition(&offset)),
                scale: scale_value(&scale),
                prefixable: prefixable.parse().unwrap(),
                offset: if offset == "-" {
                    None
                } else {
                    Some(scale_value(&offset))
                },
                name_aliases: aliases(&names),
                symbol_aliases: aliases(&symbols),
            },
        )
        .collect()
}

fn scale_value(text: &str) -> f64 {
    match text {
        "std::f64::consts::PI/180.0" => std::f64::consts::PI / 180.0,
        "2*pi" => std::f64::consts::TAU,
        "pi/30" => std::f64::consts::PI / 30.0,
        _ => match text.split_once('/') {
            Some((n, d)) => n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap(),
            None => text.parse().unwrap(),
        },
    }
}

fn exact_definition(text: &str) -> (u128, u128, i16, i16) {
    if text == "std::f64::consts::PI/180.0" {
        return (1, 180, 0, 1);
    }
    if text == "2*pi" {
        return (2, 1, 0, 1);
    }
    if text == "pi/30" {
        return (1, 30, 0, 1);
    }
    if let Some((n, d)) = text.split_once('/') {
        return (n.parse().unwrap(), d.parse().unwrap(), 0, 0);
    }
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let mut n = format!("{whole}{fraction}")
        .parse::<u128>()
        .expect("exact unit coefficient");
    let mut power = exponent.parse::<i16>().unwrap() - fraction.len() as i16;
    while n != 0 && n % 10 == 0 {
        n /= 10;
        power += 1;
    }
    (n, 1, power, 0)
}

fn aliases(text: &str) -> Vec<String> {
    text.split(';')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn records<const N: usize>(path: &str) -> Vec<[String; N]> {
    println!("cargo:rerun-if-changed={path}");
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| {
            let row: Vec<_> = line.split(',').map(str::to_owned).collect();
            row.try_into()
                .unwrap_or_else(|_| panic!("expected {N} fields in {path}: {line}"))
        })
        .collect()
}
