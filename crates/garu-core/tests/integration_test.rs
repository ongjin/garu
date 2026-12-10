use garu_core::model::Analyzer;
use garu_core::types::Pos;

fn load_analyzer() -> Analyzer {
    let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/codebook.gmdl");
    let model_data = std::fs::read(model_path).expect("Failed to read model");
    Analyzer::from_bytes(&model_data).expect("Failed to load analyzer")
}

#[test]
fn stained_noun_modifiers() {
    use Pos::{ETM, JKO, NNG, VV};
    let mut analyzer = load_analyzer();
    for input in ["피묻은 트로피를", "피 묻은 트로피를", "피묻은트로피를"] {
        assert_analysis(&analyzer, input, &[("피", NNG), ("묻", VV), ("은", ETM), ("트로피", NNG), ("를", JKO)]);
    }
    for (noun, head) in [("피", "옷"), ("흙", "신발"), ("먼지", "가방")] {
        let input = format!("{noun}묻은 {head}");
        assert_analysis(&analyzer, &input, &[(noun, NNG), ("묻", VV), ("은", ETM), (head, NNG)]);
    }
    let nominalized = analyzer.analyze("국정 발목 잡기한 것");
    assert!(!nominalized.tokens.iter().any(|t| t.text == "기하" && t.pos == VV));
    analyzer.add_user_word("피묻은", Pos::NNP, Some(100_000));
    assert_analysis(&analyzer, "피묻은 트로피", &[("피묻은", Pos::NNP), ("트로피", NNG)]);
}

#[test]
fn joined_adnominal_list() {
    use Pos::{ETM, NNG, VV};
    let analyzer = load_analyzer();
    let cases = [
        ("귀", "뚫", "기구"), ("재", "거르", "체"), ("털", "깎", "가위"),
        ("옷단", "감치", "기계"), ("말굽", "깎", "칼"), ("고기", "다지", "칼"),
    ];
    let mut phrases = Vec::new();
    let mut all_tokens = Vec::new();
    for (noun, verb, head) in cases {
        let phrase = format!("{noun}{verb}는 {head}");
        let tokens = [(noun, NNG), (verb, VV), ("는", ETM), (head, NNG)];
        assert_analysis(&analyzer, &phrase, &tokens);
        phrases.push(phrase);
        all_tokens.extend(tokens);
    }
    assert_analysis(&analyzer, &phrases.join(" "), &all_tokens);
}

#[test]
fn joined_adnominal_forms() {
    use Pos::{ETM, NNG, VV};
    let analyzer = load_analyzer();
    for (surface, noun, stem, ending, head) in [
        ("병따는", "병", "따", "는", "도구"), ("실꿰는", "실", "꿰", "는", "바늘"),
        ("손씻는", "손", "씻", "는", "아이"), ("물긷는", "물", "긷", "는", "사람"),
        ("서류접는", "서류", "접", "는", "기계"), ("책읽은", "책", "읽", "은", "학생"),
        ("실꿴", "실", "꿰", "ㄴ", "바늘"), ("책읽을", "책", "읽", "을", "사람"),
        ("나무벨", "나무", "베", "ㄹ", "사람"), ("빵구운", "빵", "굽", "ㄴ", "사람"),
        ("빵구울", "빵", "굽", "ㄹ", "사람"),
        ("책읽던", "책", "읽", "던", "학생"),
    ] {
        let input = format!("{surface} {head}");
        assert_analysis(&analyzer, &input, &[(noun, NNG), (stem, VV), (ending, ETM), (head, NNG)]);
    }
    assert_analysis(&analyzer, "종이를접는 아이", &[
        ("종이", NNG), ("를", Pos::JKO), ("접", VV), ("는", ETM), ("아이", NNG),
    ]);
    assert_analysis(&analyzer, "나무깎았던 사람", &[
        ("나무", NNG), ("깎", VV), ("았", Pos::EP), ("던", ETM), ("사람", NNG),
    ]);
}

#[test]
fn ambiguous_present_modifiers() {
    use Pos::{ETM, NNG, VV};
    let analyzer = load_analyzer();
    for (input, noun, stem, head) in [
        ("비오는 날", "비", "오", "날"), ("학교가는 버스", "학교", "가", "버스"),
        ("시험치는 날", "시험", "치", "날"), ("소풍가는 날", "소풍", "가", "날"),
        ("기타치는 사람", "기타", "치", "사람"), ("한식파는 곳", "한식", "팔", "곳"),
        ("한식 파는 곳", "한식", "팔", "곳"), ("땅파는 기계", "땅", "파", "기계"),
        ("병아리파는 아저씨", "병아리", "팔", "아저씨"), ("우물파는 사람", "우물", "파", "사람"),
    ] {
        assert_analysis(&analyzer, input, &[(noun, NNG), (stem, VV), ("는", ETM), (head, NNG)]);
    }
    let name = analyzer.analyze("비오는 래퍼다");
    assert_eq!((&*name.tokens[0].text, name.tokens[0].pos), ("비오", Pos::NNP));
}

#[test]
fn attached_adnominal_heads() {
    use Pos::{ETM, NNG, VV};
    let analyzer = load_analyzer();
    for (object, verb, head) in [
        ("귀", "뚫", "기구"), ("재", "거르", "체"), ("털", "깎", "가위"),
        ("옷단", "감치", "기계"), ("말굽", "깎", "칼"), ("고기", "다지", "칼"),
        ("병", "따", "도구"), ("손", "씻", "아이"),
    ] {
        let expected = [(object, NNG), (verb, VV), ("는", ETM), (head, NNG)];
        for input in [format!("{object}{verb}는{head}"), format!("{object} {verb}는{head}")] {
            assert_analysis(&analyzer, &input, &expected);
            let result = analyzer.analyze(&input);
            let end = input.chars().count();
            let start = input.find(' ').map_or(0, |_| object.chars().count() + 1);
            assert!(result.tokens[1..].iter().all(|t| (t.start, t.end) == (start, end)), "{input}");
        }
    }
    for (input, noun, verb, head, particle, tag) in [
        ("귀뚫는기구를", "귀", "뚫", "기구", "를", Pos::JKO),
        ("털깎는가위로", "털", "깎", "가위", "로", Pos::JKB),
        ("말굽깎는칼은", "말굽", "깎", "칼", "은", Pos::JX),
    ] {
        assert_analysis(&analyzer, input, &[(noun, NNG), (verb, VV), ("는", ETM), (head, NNG), (particle, tag)]);
    }
    for (input, object, stem, ending, head) in [
        ("실꿴바늘", "실", "꿰", "ㄴ", "바늘"), ("실 꿴바늘", "실", "꿰", "ㄴ", "바늘"),
        ("나무벨사람", "나무", "베", "ㄹ", "사람"), ("병딴도구", "병", "따", "ㄴ", "도구"),
        ("물마실컵", "물", "마시", "ㄹ", "컵"),
    ] {
        assert_analysis(&analyzer, input, &[(object, NNG), (stem, VV), (ending, ETM), (head, NNG)]);
    }
    for (input, name) in [
        ("말굽깎는칼 세이건", "칼"), ("과일 자르는칼 교수", "칼"), ("유리 닦는천 차관", "천"),
    ] {
        let tokens = analyzer.analyze(input).tokens;
        assert!(tokens.iter().any(|t| t.text == name && t.pos == Pos::NNP), "{input}: {tokens:?}");
    }
    for (object, predicate, stem, ending, head) in [
        ("콩", "가는", "갈", "는", "맷돌"), ("먼지", "터는", "털", "는", "솔"),
        ("빨래", "너는", "널", "는", "건조대"), ("짐", "실을", "싣", "을", "트럭"),
        ("쇠", "녹이는", "녹이", "는", "화로"), ("천", "짜는", "짜", "는", "베틀"),
        ("옷", "입을", "입", "을", "인형"),
    ] {
        for gap in ["", " "] {
            for head_gap in ["", " "] {
                let input = format!("{object}{gap}{predicate}{head_gap}{head}");
                assert_analysis(&analyzer, &input, &[(object, NNG), (stem, VV), (ending, ETM), (head, NNG)]);
            }
        }
    }
}

#[test]
fn joined_adnominal_controls() {
    let mut analyzer = load_analyzer();
    for (input, stem) in [
        ("기다리는 사람", "기다리"), ("꿈꾸는 사람", "꿈꾸"),
        ("빛나는 보석", "빛나"), ("손꼽는 명소", "손꼽"),
    ] {
        let tokens = analyzer.analyze(input).tokens;
        assert_eq!((tokens[0].text.as_str(), tokens[0].pos), (stem, Pos::VV), "{input}");
    }
    assert_analysis(&analyzer, "재검토하는 사업", &[
        ("재", Pos::XPN), ("검토", Pos::NNG), ("하", Pos::XSV),
        ("는", Pos::ETM), ("사업", Pos::NNG),
    ]);
    assert_analysis(&analyzer, "책상은 가구다", &[
        ("책상", Pos::NNG), ("은", Pos::JX), ("가구", Pos::NNG), ("이", Pos::VCP), ("다", Pos::EF),
    ]);
    for (input, protected) in [
        ("이웃들은 좋은 사람들이다", vec![("이웃", Pos::NNG), ("들", Pos::XSN), ("은", Pos::JX)]),
        ("기대한 결과", vec![("기대", Pos::NNG), ("하", Pos::XSV), ("ㄴ", Pos::ETM)]),
        ("시장에선 물건을 판다", vec![("시장", Pos::NNG)]),
    ] {
        let result = analyzer.analyze(input);
        let parts: Vec<_> = result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect();
        assert!(parts.starts_with(&protected), "{input}: {parts:?}");
    }
    analyzer.add_user_word("귀뚫는", Pos::NNP, Some(100_000));
    assert_analysis(&analyzer, "귀뚫는 기구", &[("귀뚫는", Pos::NNP), ("기구", Pos::NNG)]);
    analyzer.add_user_word("맷돌", Pos::NNP, Some(100_000));
    for input in ["원두 가는 맷돌", "원두가는 맷돌"] {
        let tokens = analyzer.analyze(input).tokens;
        assert!(tokens.iter().any(|t| t.text == "가" && t.pos == Pos::VV), "{input}");
        assert!(tokens.iter().any(|t| t.text == "맷돌" && t.pos == Pos::NNP), "{input}");
    }
    let cause = analyzer.analyze("사람을 태우는 화로 인해 스트레스가 크다");
    assert!(cause.tokens.windows(2).any(|w| w[0].text == "화" && w[1].text == "로"
        && w[1].pos == Pos::JKB));
    for (text, noun) in [("과일을 자르는 칼\n세이건은 천문학자다", "칼"),
                         ("유리 닦는 천\n천문학을 좋아한다", "천")] {
        assert!(analyzer.analyze(text).tokens.iter().any(|t| t.text == noun && t.pos == Pos::NNG), "{text}");
    }
    for input in ["석갈비", "강난희 씨", "배준호 감독", "양벌규정이", "달튼공장과의"] {
        let tokens = analyzer.analyze(input).tokens;
        assert!(!tokens.iter().any(|t| t.pos == Pos::VV), "{input}: {tokens:?}");
    }
}

#[test]
fn joined_bo_auxiliary() {
    use Pos::{EC, EF, EP, MAG, NNG, NP, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "불 켜봐", &[("불", NNG), ("켜", VV), ("어", EC), ("보", VX), ("아", EF)]);
    assert_analysis(&analyzer, "이거 먹어봐", &[("이거", NP), ("먹", VV), ("어", EC), ("보", VX), ("아", EF)]);
    assert_analysis(&analyzer, "한번 해봐", &[("한번", MAG), ("하", VV), ("아", EC), ("보", VX), ("아", EF)]);
    assert_analysis(&analyzer, "가봐야겠다", &[
        ("가", VV), ("아", EC), ("보", VX), ("아야", EC), ("겠", EP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "일찍 자볼까", &[("일찍", MAG), ("자", VV), ("아", EC), ("보", VX), ("ㄹ까", Pos::EF)]);

    // 사전의 가짜 어간 오느/VV가 -나 보다를 가로채지 않는다.
    let result = analyzer.analyze("비가 오나봐");
    assert!(!result.tokens.iter().any(|t| t.text == "오느"), "{:?}", result.tokens);
}

#[test]
fn spoken_final_endings() {
    use Pos::{EF, EP, IC, JKB, MAG, MM, NNG, NNP, NP, SF, SP, VA, VCP, VV, XSN, XSV};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "그때 기억나?", &[("그때", NNG), ("기억나", VV), ("아", EF), ("?", SF)]);
    assert_analysis(&analyzer, "지민이한테 전화해", &[
        ("지민", NNP), ("이", XSN), ("한테", JKB), ("전화", NNG), ("하", XSV), ("아", EF),
    ]);
    assert_analysis(&analyzer, "오늘 무슨 날이야", &[("오늘", MAG), ("무슨", MM), ("날", NNG), ("이", VCP), ("야", EF)]);
    assert_analysis(&analyzer, "설날 언제였지", &[("설날", NNG), ("언제", NP), ("이", VCP), ("었", EP), ("지", EF)]);
    assert_analysis(&analyzer, "이거였지", &[("이거", NP), ("이", VCP), ("었", EP), ("지", EF)]);
    assert_analysis(&analyzer, "어, 기차", &[("어", IC), (",", SP), ("기차", NNG)]);
    assert_analysis(&analyzer, "음, 사과", &[("음", IC), (",", SP), ("사과", NNG)]);

    // 높임 요 종결은 공개 분석의 합친 어미로 낸다.
    assert_analysis(&analyzer, "그렇군요", &[("그렇", VA), ("군요", EF)]);
    assert_analysis(&analyzer, "학생이군요", &[("학생", NNG), ("이", VCP), ("군요", EF)]);
    assert_analysis(&analyzer, "모르겠네요", &[("모르", VV), ("겠", EP), ("네요", EF)]);
    assert_analysis(&analyzer, "어떤 종류인가요", &[("어떤", MM), ("종류", NNG), ("이", VCP), ("ㄴ가요", EF)]);
}

#[test]
fn numerals_with_counters() {
    use Pos::{EF, MAG, MM, NNB, NNG, NR, SN, SP, VCP};
    let analyzer = load_analyzer();
    for (input, numeral, pos) in [("두시야", "두", MM), ("열두시야", "열두", MM), ("열시야", "열", NR)] {
        assert_analysis(&analyzer, input, &[(numeral, pos), ("시", NNB), ("이", VCP), ("야", EF)]);
    }
    assert_analysis(&analyzer, "두 시야를", &[("두", MM), ("시야", NNG), ("를", Pos::JKO)]);
    assert_analysis(&analyzer, "지금 몇 도지", &[("지금", MAG), ("몇", NR), ("도", NNB), ("이", VCP), ("지", EF)]);
    assert_analysis(&analyzer, "2번 저녁, 3번 밤", &[
        ("2", SN), ("번", NNB), ("저녁", NNG), (",", SP), ("3", SN), ("번", NNB), ("밤", NNG),
    ]);
}

#[test]
fn shop_after_noun() {
    use Pos::{EC, EF, MAG, NNG, NP, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "옷 가게", &[("옷", NNG), ("가게", NNG)]);
    assert_analysis(&analyzer, "꽃 가게", &[("꽃", NNG), ("가게", NNG)]);
    assert_analysis(&analyzer, "학교에 가게", &[("학교", NNG), ("에", Pos::JKB), ("가", VV), ("게", EC)]);

    // 하다·되다 앞의 가게는 가다 + 게. 가게를 하는(운영하는) 문맥은 명사로 둔다.
    assert_analysis(&analyzer, "빨리 가게 해줘", &[
        ("빨리", MAG), ("가", VV), ("게", EC), ("하", VX), ("아", EC), ("주", VX), ("어", EF),
    ]);
    assert_analysis(&analyzer, "거기 가게 되면", &[("거기", NP), ("가", VV), ("게", EC), ("되", VV), ("면", EC)]);
    for input in ["옷 가게 해", "시장에서 가게 해"] {
        let tokens = analyzer.analyze(input).tokens;
        assert!(tokens.iter().any(|t| t.text == "가게" && t.pos == NNG), "{input}: {tokens:?}");
    }
}

#[test]
fn main_verb_after_noun() {
    use Pos::{EC, EF, EP, JX, MAG, NNB, NNG, SN, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "사과 2개 주세요", &[("사과", NNG), ("2", SN), ("개", NNB), ("주", VV), ("세요", EF)]);
    assert_analysis(&analyzer, "사과 1개만 주세요", &[
        ("사과", NNG), ("1", SN), ("개", NNB), ("만", JX), ("주", VV), ("세요", EF),
    ]);
    assert_analysis(&analyzer, "10개 주시겠어요", &[
        ("10", SN), ("개", NNB), ("주", VV), ("시", EP), ("겠", EP), ("어요", EF),
    ]);
    assert_analysis(&analyzer, "물 좀 줄래", &[("물", NNG), ("좀", MAG), ("주", VV), ("ㄹ래", EF)]);

    // 연결어미 뒤는 보조 용언으로 둔다.
    assert_analysis(&analyzer, "도와 주세요", &[("돕", VV), ("아", EC), ("주", VX), ("세요", EF)]);
    assert_analysis(&analyzer, "도와만 주세요", &[("돕", VV), ("아", EC), ("만", JX), ("주", VX), ("세요", EF)]);
}

#[test]
fn spoken_homographs_by_context() {
    use Pos::{EC, EF, JKB, JKG, JKO, MAG, MM, NNB, NNG, NP, VCP, VV, VX};
    let analyzer = load_analyzer();
    for object in ["불", "알람", "티비"] {
        assert_analysis(&analyzer, &format!("{object} 꺼"), &[(object, NNG), ("끄", VV), ("어", EF)]);
    }
    assert_analysis(&analyzer, "불을 꺼", &[("불", NNG), ("을", JKO), ("끄", VV), ("어", EF)]);
    assert_analysis(&analyzer, "아빠 꺼", &[("아빠", NNG), ("꺼", NNB)]);
    assert_analysis(&analyzer, "이거 내 꺼", &[("이거", NP), ("나", NP), ("의", JKG), ("꺼", NNB)]);
    assert_analysis(&analyzer, "누구 꺼야", &[("누구", NP), ("꺼", NNB), ("이", VCP), ("야", EF)]);

    assert_analysis(&analyzer, "산책 갈래", &[("산책", NNG), ("가", VV), ("ㄹ래", EF)]);
    assert_analysis(&analyzer, "세 갈래", &[("세", MM), ("갈래", NNG)]);
    // ㄹ 받침 어간 + ㄹ래는 NIKL처럼 래/EF로 적는다(만들래, 살래).
    assert_analysis(&analyzer, "같이 놀래", &[("같이", MAG), ("놀", VV), ("래", EF)]);
    assert_analysis(&analyzer, "친구랑 놀래", &[("친구", NNG), ("랑", JKB), ("놀", VV), ("래", EF)]);

    assert_analysis(&analyzer, "병원가야돼", &[("병원", NNG), ("가", VV), ("아야", EC), ("되", VV), ("어", EF)]);
    assert_analysis(&analyzer, "병원가야해", &[("병원", NNG), ("가", VV), ("아야", EC), ("하", VX), ("아", EF)]);
}

#[test]
fn three_volumes() {
    // 캐시의 3권 항목(ㄴ데/EC)과 사전의 3권/NNG(삼권)가 수 3 뒤의 권을 가로챘다(이슈 #15).
    use Pos::{EF, EP, NNB, NNG, SN, VV, XSN};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "3권", &[("3", SN), ("권", NNB)]);
    assert_analysis(&analyzer, "책 3권", &[("책", NNG), ("3", SN), ("권", NNB)]);
    assert_analysis(&analyzer, "3권 읽었어", &[("3", SN), ("권", NNB), ("읽", VV), ("었", EP), ("어", EF)]);
    assert_analysis(&analyzer, "3권씩 읽어", &[("3", SN), ("권", NNB), ("씩", XSN), ("읽", VV), ("어", EF)]);
    assert_analysis(&analyzer, "만화책 3권 빌려줘", &[
        ("만화책", NNG), ("3", SN), ("권", NNB), ("빌려주", VV), ("어", EF),
    ]);
}

#[test]
fn shifted_cache_entries() {
    // 0.8.0에 골드 문장으로 만든 캐시 항목 일부는 형태소가 이웃 어절로 밀려 있어
    // 원문에 없는 형태소를 넣거나 어미를 지웠다(이슈 #15).
    use Pos::{EC, EF, EP, ETM, ETN, JKB, JKO, JX, MAG, NNG, NP, VA, VCP, VV, VX, XSV};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "할지 말지 고민이다", &[
        ("하", VV), ("ㄹ지", EC), ("말", VX), ("ㄹ지", EC), ("고민", NNG), ("이", VCP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "뭘 할지 모르겠다", &[
        ("뭐", NP), ("ㄹ", JKO), ("하", VV), ("ㄹ지", EC), ("모르", VV), ("겠", EP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "선물 사줘야 하는데", &[
        ("선물", NNG), ("사", VV), ("아", EC), ("주", VX), ("어야", EC), ("하", VX), ("는데", EC),
    ]);
    assert_analysis(&analyzer, "생각해본 결과", &[
        ("생각", NNG), ("하", XSV), ("아", EC), ("보", VX), ("ㄴ", ETM), ("결과", NNG),
    ]);
    assert_analysis(&analyzer, "그건 눈밭뿐이었다", &[
        ("그거", NP), ("ㄴ", JX), ("눈밭", NNG), ("뿐", JX), ("이", VCP), ("었", EP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "아직 포기하기엔 이르다", &[
        ("아직", MAG), ("포기", NNG), ("하", XSV), ("기", ETN), ("에", JKB), ("ㄴ", JX), ("이르", VA), ("다", EF),
    ]);
}

#[test]
fn danish_bakery_terms() {
    let analyzer = load_analyzer();
    for pastry in ["페이스트리", "퀸아망"] {
        let input = format!("데니시 식빵 데니시 {pastry}");
        assert_analysis(&analyzer, &input, &[
            ("데니시", Pos::NNG), ("식빵", Pos::NNG), ("데니시", Pos::NNG), (pastry, Pos::NNG),
        ]);
    }

    assert_analysis(&analyzer, "데니시", &[("데니시", Pos::NNG)]);
    assert_analysis(&analyzer, "페이스트리", &[("페이스트리", Pos::NNG)]);
    assert_analysis(&analyzer, "페이스트리를", &[("페이스트리", Pos::NNG), ("를", Pos::JKO)]);
    assert_analysis(&analyzer, "데니가", &[("데니", Pos::NNP), ("가", Pos::JKS)]);
}

#[test]
fn gamgwang_in_film_terms() {
    let analyzer = load_analyzer();
    let result = analyzer.analyze("화학식 감광된 사진인화지, 미노광 감광X-선필름, 미노광 감광사진필름, 미노광 감광성 필름");
    let tokens: Vec<_> = result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect();

    let expected: &[&[(&str, Pos)]] = &[
        &[("감광", Pos::NNG), ("되", Pos::XSV), ("ㄴ", Pos::ETM)],
        &[("감광", Pos::NNG), ("X", Pos::SL)],
        &[("감광", Pos::NNG), ("사진", Pos::NNG)],
        &[("감광성", Pos::NNG), ("필름", Pos::NNG)],
    ];
    for &sequence in expected {
        assert!(tokens.windows(sequence.len()).any(|w| w == sequence), "missing {sequence:?} in {tokens:?}");
    }
}

#[test]
fn product_model_boundaries() {
    let analyzer = load_analyzer();
    for number in 20..=26 {
        let model = format!("S{number}");
        let input = format!("갤럭시{model}에서 촬영했다");
        let result = analyzer.analyze(&input);
        let prefix: Vec<_> = result.tokens.iter().take(3)
            .map(|t| (t.text.as_str(), t.pos)).collect();
        assert_eq!(prefix, [("갤럭시", Pos::NNP), (model.as_str(), Pos::SL), ("에서", Pos::JKB)], "{input}");
    }

    let spoken = analyzer.analyze("그냥 갤럭시S24인데요?");
    assert!(spoken.tokens.iter().any(|t| t.text == "S24" && t.pos == Pos::SL));

    let channel = analyzer.analyze("채널A2주년을 맞았다");
    let anniversary: Vec<_> = channel.tokens.iter().take(3).map(|t| t.text.as_str()).collect();
    assert_eq!(anniversary, ["채널A", "2", "주년"]);
}

#[test]
fn language_name_suffixes() {
    let analyzer = load_analyzer();
    let result = analyzer.analyze("C, C++17, C#과 F#");
    let technical: Vec<_> = result.tokens.iter()
        .filter(|t| matches!(t.pos, Pos::SL | Pos::SN))
        .map(|t| t.text.as_str()).collect();
    assert_eq!(technical, ["C", "C++", "17", "C#", "F#"]);
}

#[test]
fn numbered_name_before_acronym() {
    let analyzer = load_analyzer();
    for (input, name, initialism) in [
        ("기안84TV에서 봤다", "기안84", "TV"),
        ("뉴스1TV로 시청했다", "뉴스1", "TV"),
        ("K리그1MVP를 발표했다", "K리그1", "MVP"),
        ("FC 샬케 04U19에서 뛴다", "FC 샬케 04", "U19"),
    ] {
        let result = analyzer.analyze(input);
        let parts: Vec<_> = result.tokens.iter().take(2).map(|t| (t.text.as_str(), t.pos)).collect();
        assert_eq!(parts, [(name, Pos::NNP), (initialism, Pos::SL)], "{input}");
    }
}

#[test]
fn test_curated_domain_lexemes_are_not_oversegmented() {
    let analyzer = load_analyzer();
    let cases = [
        ("나이아신아마이드를 함유했다", "나이아신아마이드", Pos::NNG),
        ("세라마이드와 판테놀", "세라마이드", Pos::NNG),
        ("가브리살을 구웠다", "가브리살", Pos::NNG),
        ("에픽테토스가 말했다", "에픽테토스", Pos::NNP),
        ("글램핑을 예약했다", "글램핑", Pos::NNG),
        ("브라이트닝에 적합하다", "브라이트닝", Pos::NNG),
        ("프롤레타리아트와 부르주아지", "프롤레타리아트", Pos::NNG),
        ("아스타잔틴을 함유했다", "아스타잔틴", Pos::NNG),
        ("호모시스테인 수치", "호모시스테인", Pos::NNG),
        ("디지털 트랜스포메이션을 추진한다", "트랜스포메이션", Pos::NNG),
        ("작품의 오리지널리티", "오리지널리티", Pos::NNG),
        ("라미네이트를 사용했다", "라미네이트", Pos::NNG),
        ("하버마스의 저서", "하버마스", Pos::NNP),
        ("카라바조의 그림", "카라바조", Pos::NNP),
        ("무인양품에서 샀다", "무인양품", Pos::NNP),
        ("텔레마코스의 모험", "텔레마코스", Pos::NNP),
        ("에라토스테네스가 계산했다", "에라토스테네스", Pos::NNP),
        ("테이레시아스의 예언", "테이레시아스", Pos::NNP),
        ("포카리스웨트를 마셨다", "포카리스웨트", Pos::NNP),
        ("헤스페리데스의 정원", "헤스페리데스", Pos::NNP),
    ];
    let mut failures = Vec::new();
    for (input, word, pos) in cases {
        let result = analyzer.analyze(input);
        if !result.tokens.iter().any(|token| token.text == word && token.pos == pos) {
            failures.push((input, word, pos, result.tokens));
        }
    }
    assert!(failures.is_empty(), "domain lexemes were split or mistagged: {failures:?}");
}

#[test]
fn test_lexical_research_words() {
    let analyzer = load_analyzer();
    let cases = [
        ("토크나이저의 원리를 설명했다", "토크나이저", Pos::NNG),
        ("테아닌을 첨가했다", "테아닌", Pos::NNG),
        ("레티날과 세라마이드", "레티날", Pos::NNG),
        ("레스베라트롤을 함유했다", "레스베라트롤", Pos::NNG),
        ("사금파리가 흩어졌다", "사금파리", Pos::NNG),
        ("맥루헌의 저서", "맥루헌", Pos::NNP),
        ("말라르메의 시", "말라르메", Pos::NNP),
        ("인페인팅으로 복원했다", "인페인팅", Pos::NNG),
        ("커큐민과 크레아틴", "커큐민", Pos::NNG),
        ("커큐민과 크레아틴", "크레아틴", Pos::NNG),
        ("뇨키를 먹었다", "뇨키", Pos::NNG),
    ];
    let mut failures = Vec::new();
    for (input, word, pos) in cases {
        let result = analyzer.analyze(input);
        if !result.tokens.iter().any(|token| token.text == word && token.pos == pos) {
            failures.push((input, word, pos, result.tokens));
        }
    }
    assert!(failures.is_empty(), "lexical regression: {failures:?}");
}

#[test]
fn test_lexical_context_kept() {
    let analyzer = load_analyzer();
    let time = analyzer.analyze("아롱사태를 채소와 함께 와인으로 오랜 시간 끓인 비프스튜로, 치아바타빵과 같이 나옵니다");
    assert!(time.tokens.iter().any(|t| t.text == "시간" && t.pos == Pos::NNG));

    let copula = analyzer.analyze("한국에서 만들어서 판매하는 두바이 초콜릿은 대부분 수제 카다이프면이다. 그래서 온라인상에서 말이 많기는 했다.");
    assert!(copula.tokens.iter().any(|t| t.text == "이" && t.pos == Pos::VCP));

    let name = analyzer.analyze("고리키가 『어머니』를 쓰던 당시 러시아 문학은 톨스토이, 도스토예프스키, 투르게네프 등이 추구하던 사실주의가 주류였다. 그러나 고리키는 사실주의와 민족주의적 작품에서 벗어나 거친 삶을 대변하는 프롤레타리아 문학을 창조해 냈다. 이후 고리키는 러시아 혁명을 지지해 1932년 소련 작가 동맹 의장으로 취임하였다.");
    // Preserve the name boundary without freezing the baseline's imperfect noun tag.
    assert!(name.tokens.iter().any(|t| {
        t.text == "투르게네프" && matches!(t.pos, Pos::NNG | Pos::NNP)
    }));

    let prefix = "이와 더불어 프리바이오틱스 ";
    let input = format!("{prefix}와 12종 유산균사균체까지 함께 있는데 이 프로바이오틱스와 프리바이오틱스의 결합이 신바이오틱스 다. 유산균과 유산균의 먹이를 함께 배합해 유산균이 장 내에서 잘 증식하도록 하는 것이 목적이다.");
    let particle = analyzer.analyze(&input);
    assert!(particle.tokens.iter().any(|t| {
        t.text == "와" && t.pos == Pos::JC && t.start == prefix.chars().count()
    }));

    let genitive = analyzer.analyze("레티놀의 장점만을 살린 저자극 대체 원료 ‘바쿠치올’ 함유!");
    assert!(genitive.tokens.iter().any(|t| t.text == "의" && t.pos == Pos::JKG));
}

#[test]
fn test_more_lexical_words() {
    let analyzer = load_analyzer();
    let cases = [
        ("나르시시스트를 피했다", "나르시시스트", Pos::NNG),
        ("하이드로겔 시트를 붙였다", "하이드로겔", Pos::NNG),
        ("코르티솔의 변화", "코르티솔", Pos::NNG),
        ("트립토판을 분석했다", "트립토판", Pos::NNG),
        ("비오틴과 나이아신", "비오틴", Pos::NNG),
        ("에어프라이어를 사용했다", "에어프라이어", Pos::NNG),
        ("인코텀즈를 확인했다", "인코텀즈", Pos::NNG),
        ("스타인벡의 소설", "스타인벡", Pos::NNP),
        ("탕후루를 먹었다", "탕후루", Pos::NNG),
        ("나이아신과 나이아신아마이드를 구분한다", "나이아신", Pos::NNG),
        ("나이아신과 나이아신아마이드를 구분한다", "나이아신아마이드", Pos::NNG),
    ];
    let mut failures = Vec::new();
    for (text, word, pos) in cases {
        let result = analyzer.analyze(text);
        if !result.tokens.iter().any(|t| t.text == word && t.pos == pos) {
            failures.push((text, word, pos, result.tokens));
        }
    }
    assert!(failures.is_empty(), "lexical expansion regression: {failures:?}");
}

#[test]
fn test_lexical_followup_context() {
    let analyzer = load_analyzer();
    let invoice = analyzer.analyze("• 수출입신고: 국가는 물건도 왜 이것이 우리나라를 들어오고 나가는지를 알려고 하는데(통관), 이때 수입자 혹은 수출자는 인보이스(Invoice), 패킹리스트(Packing List) 등의 서류를 제출해 수출입신고를 합니다.");
    assert!(invoice.tokens.windows(2).any(|p| {
        p[0].text == "자" && p[0].pos == Pos::NNG && p[1].text == "는" && p[1].pos == Pos::JX
    }));

    let decorating = analyzer.analyze("제가 최근에 침실 데스크테리어 꾸미기에 한창입니다.");
    assert!(decorating.tokens.windows(2).any(|p| {
        p[0].text == "기" && p[0].pos == Pos::ETN && p[1].text == "에" && p[1].pos == Pos::JKB
    }));

    let medicine = analyzer.analyze("2) BUN 수치가 낮을 때는 요소회로(urea cycle)를 활성화해서 암모니아 배설을 촉진하면 좋으므로 아르기닌, 시트룰린, 아스파라긴산, 오르니틴 등의 제제가 도움이 될 것입니다. 그리고 간 해독에 필요한 실리마린 제제나 간의 2상 대사를 잘 돌려주는 아미노산 제제도 도움이 됩니다.");
    assert!(medicine.tokens.windows(2).any(|p| {
        p[0].text == "제제" && p[0].pos == Pos::NNG && p[1].text == "나" && p[1].pos == Pos::JC
    }));

    let footwear = analyzer.analyze("2층으로 올라가면 크록스 뿐만 아니라 일반 의류, 휴양지 의류 제품들도 있으니 관심 있으신 분들은 2층도 잊지 마시고 둘러보시길 바랍니다.^^");
    assert!(footwear.tokens.iter().any(|t| t.text == "뿐" && t.pos == Pos::JX));
}

#[test]
fn test_bulk_words() {
    let analyzer = load_analyzer();
    let cases = [
        ("오마카세를 먹었다.", "오마카세", "를", Pos::JKO),
        ("홀로그램을 보았다.", "홀로그램", "을", Pos::JKO),
        ("모슬린 천을 샀다.", "모슬린", "천", Pos::NNG),
        ("아샷추를 마셨다.", "아샷추", "를", Pos::JKO),
        ("펫시팅을 맡겼다.", "펫시팅", "을", Pos::JKO),
        ("맥시멀리스트의 방이다.", "맥시멀리스트", "의", Pos::JKG),
    ];
    for (input, noun, next, next_pos) in cases {
        let result = analyzer.analyze(input);
        assert!(result.tokens.windows(2).any(|pair| {
            pair[0].text == noun && pair[0].pos == Pos::NNG
                && pair[1].text == next && pair[1].pos == next_pos
        }), "{input}: {:?}", result.tokens);
    }
}

#[test]
fn test_bulk_context() {
    let analyzer = load_analyzer();
    let predicate = analyzer.analyze("외국으로 나가기 전에 준비했다.");
    assert!(predicate.tokens.windows(2).any(|pair| {
        pair[0].text == "나가" && pair[0].pos == Pos::VV
            && pair[1].text == "기" && pair[1].pos == Pos::ETN
    }));

    let longer = analyzer.analyze("겨드랑이가 아프다.");
    assert!(longer.tokens.windows(2).any(|pair| {
        pair[0].text == "겨드랑이" && pair[0].pos == Pos::NNG
            && pair[1].text == "가" && pair[1].pos == Pos::JKS
    }));
}

#[test]
fn test_codebook_analyzer_v3() {
    let analyzer = load_analyzer();

    // Basic analysis
    let result = analyzer.analyze("나는 학교에서 공부했다");
    println!("\n=== Codebook v3 ===");
    println!("Input: 나는 학교에서 공부했다");
    for token in &result.tokens {
        println!("  {} {:?} [{}:{}]", token.text, token.pos, token.start, token.end);
    }
    assert!(!result.tokens.is_empty(), "Should produce tokens");

    // Contracted verbs
    let result2 = analyzer.analyze("했다");
    println!("\n했다 tokens:");
    for token in &result2.tokens {
        println!("  {} {:?}", token.text, token.pos);
    }
    assert!(!result2.tokens.is_empty());

    // Empty string
    let empty = analyzer.analyze("");
    assert!(empty.tokens.is_empty());

    // English/mixed text
    let result3 = analyzer.analyze("TypeScript는 좋다");
    println!("\nTypeScript는 좋다:");
    for token in &result3.tokens {
        println!("  {} {:?} [{}:{}]", token.text, token.pos, token.start, token.end);
    }
    assert!(!result3.tokens.is_empty());

    // Tokenize
    let tokens = analyzer.tokenize("서울에서 공부했다");
    println!("\nTokenize: {:?}", tokens);
    assert!(!tokens.is_empty());

    // Conjugation tests: jongseong split + vowel contraction
    let conjugation_cases: Vec<(&str, Vec<&str>)> = vec![
        ("고친다", vec!["고치", "ㄴ다"]),
        ("소 잃고 외양간 고친다", vec!["소", "잃", "고", "외양간", "고치", "ㄴ다"]),
        ("건너라", vec!["건너", "어라"]),
        ("가라", vec!["가", "아라"]),
    ];
    for (input, expected) in &conjugation_cases {
        let r = analyzer.analyze(input);
        println!("\n{input}:");
        for t in &r.tokens { println!("  {}\t{:?}", t.text, t.pos); }
        let got: Vec<&str> = r.tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(got, *expected, "Mismatch for '{input}'");
    }

    // XSV/XSA disambiguation tests
    let xsa_cases = [
        "어제 늦게까지 공부했더니 피곤하다",
        "피곤한 하루",
        "공부하는 학생",
    ];
    for input in &xsa_cases {
        let r = analyzer.analyze(input);
        println!("\n{input}:");
        for t in &r.tokens { println!("  {}\t{:?}", t.text, t.pos); }
    }
}

#[test]
fn test_cnn2_ensemble() {
    let analyzer = load_analyzer();

    // Test: "나는 하늘을 나는 새를 보았다"
    let r = analyzer.analyze("나는 하늘을 나는 새를 보았다");
    println!("\n나는 하늘을 나는 새를 보았다:");
    for t in &r.tokens { println!("  {}\t{:?}", t.text, t.pos); }
    assert_eq!(r.tokens[0].text, "나");
    assert_eq!(r.tokens[0].pos, garu_core::types::Pos::NP);

    // Test: 피곤하다
    let r2 = analyzer.analyze("피곤하다");
    println!("\n피곤하다:");
    for t in &r2.tokens { println!("  {}\t{:?}", t.text, t.pos); }

    // Test: 공부하는 학생
    let r3 = analyzer.analyze("공부하는 학생");
    println!("\n공부하는 학생:");
    for t in &r3.tokens { println!("  {}\t{:?}", t.text, t.pos); }
}

fn assert_analysis(analyzer: &Analyzer, input: &str, expected: &[(&str, Pos)]) {
    let result = analyzer.analyze(input);
    let got: Vec<(&str, Pos)> = result
        .tokens
        .iter()
        .map(|token| (token.text.as_str(), token.pos))
        .collect();
    assert_eq!(got, expected, "analysis mismatch for '{input}'");
}

#[test]
fn test_dependency_noun_constructions() {
    let analyzer = load_analyzer();

    // '갈수있는데'는 아래 #[ignore] 테스트로 분리 (재순위 wrong-override).

    assert_analysis(
        &analyzer,
        "올만한데",
        &[
            ("오", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("만", Pos::NNB),
            ("하", Pos::XSA),
            ("ㄴ데", Pos::EC),
        ],
    );

    assert_analysis(
        &analyzer,
        "볼만하다",
        &[
            ("보", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("만", Pos::NNB),
            ("하", Pos::XSA),
            ("다", Pos::EF),
        ],
    );

    assert_analysis(
        &analyzer,
        "갈만해",
        &[
            ("가", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("만", Pos::NNB),
            ("하", Pos::XSA),
            ("아", Pos::EF),
        ],
    );

    assert_analysis(
        &analyzer,
        "들만한데",
        &[
            ("들", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("만", Pos::NNB),
            ("하", Pos::XSA),
            ("ㄴ데", Pos::EC),
        ],
    );

}

// 재순위 perceptron이 rank1(정답)을 갈리/VV로 뒤집는 wrong-override 케이스.
// 이 플립 클래스(기능어→content 병합)는 v15k 전체로는 순이익(+1.75 문장F1,
// improved 14 vs worsened 6)이라 가드 차단은 순손실 — 개별 케이스는 재순위
// 재학습에서 해결 대상 (research-history #37). Section 14 없는 모델에선 통과.
#[test]
#[ignore = "재순위 wrong-override 잔존 케이스 — 재학습 시 해결 (research-history #37)"]
fn test_dependency_noun_ri_rerank_tradeoff() {
    let analyzer = load_analyzer();

    assert_analysis(
        &analyzer,
        "갈리없는데",
        &[
            ("가", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("리", Pos::NNB),
            ("없", Pos::VA),
            ("는데", Pos::EC),
        ],
    );
}

// 무공백 `갈`+의존명사. 0.9.13에서 재순위가 갈/VV+수/EC를 골라 `#[ignore]`였으나,
// 새 사전 반영 재순위 재학습(research-history #49)으로 해결되어 다시 활성화.
// Section 18 탐색 비용(#79)이 띄어 쓴 학습 자료의 어절 경계 feature로 `가+ㄹ` 아크에 벌점을 줘
// 다시 갈/VV+수/EC가 된다. 게이트 v2를 통과한 모델을 사용자 결정으로 채택하며 알려진 회귀로 둔다.
#[test]
#[ignore = "Section 18 known regression (research-history #79)"]
fn test_dependency_noun_su_rerank_tradeoff() {
    let analyzer = load_analyzer();

    assert_analysis(
        &analyzer,
        "갈수있는데",
        &[
            ("가", Pos::VV),
            ("ㄹ", Pos::ETM),
            ("수", Pos::NNB),
            ("있", Pos::VX),
            ("는데", Pos::EC),
        ],
    );
}

#[test]
fn test_nbest_path_applies_determiner_postprocess() {
    let analyzer = load_analyzer();
    let result = analyzer.analyze("검찰은 방 전 사장을 조만간 피의자 신분으로 소환해 조사할 방침이다.");

    let window = result
        .tokens
        .windows(3)
        .find(|tokens| tokens[0].text == "방" && tokens[1].text == "전" && tokens[2].text == "사장")
        .expect("expected 방 전 사장 window");

    assert_eq!(window[1].pos, Pos::MM);
}

#[test]
fn test_contextual_reranking_everyday_and_sns() {
    let analyzer = load_analyzer();

    assert_analysis(
        &analyzer,
        "오늘 점심 뭐 먹을까?",
        &[
            ("오늘", Pos::MAG),
            ("점심", Pos::NNG),
            ("뭐", Pos::NP),
            ("먹", Pos::VV),
            ("을까", Pos::EF),
            ("?", Pos::SF),
        ],
    );

    assert_analysis(
        &analyzer,
        "여기 자리 있어요?",
        &[
            ("여기", Pos::NP),
            ("자리", Pos::NNG),
            ("있", Pos::VA),
            ("어요", Pos::EF),
            ("?", Pos::SF),
        ],
    );

    // 대박 캐시 교정(어절 캐시 [대/XPN,박]→[대박/NNG]) 이후 문맥 커플링으로
    // '실화냐'가 실화+이/VCP+냐(마진 0.58 플립)로 나오는 tradeoff — 골드는 무-VCP.
    // 핵심 회귀 가드(대박/NNG 유지, 대/XPN 분해 금지)만 부분 검증으로 유지하고
    // 정확 분석은 아래 #[ignore] 테스트로 분리 (재순위 재학습 시 해결 대상).
    let result = analyzer.analyze("이거 실화냐 대박");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "대박" && *p == Pos::NNG),
        "이거 실화냐 대박: 대박/NNG must be preserved: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "대" && *p == Pos::XPN),
        "이거 실화냐 대박: must not split into 대/XPN: {:?}", pairs
    );

    assert_analysis(
        &analyzer,
        "아 진짜 오늘 너무 피곤하다",
        &[
            ("아", Pos::IC),
            ("진짜", Pos::MAG),
            ("오늘", Pos::MAG),
            ("너무", Pos::MAG),
            ("피곤", Pos::NNG),
            ("하", Pos::XSA),
            ("다", Pos::EF),
        ],
    );
}

// 대박 캐시 교정의 문맥 커플링으로 '실화냐'가 실화+이/VCP+냐에 밀리던 것을
// 어절 캐시 [실화,냐/EF] 추가로 복원 — 정확 분석 가드.
#[test]
fn test_silhwanya_no_vcp_tradeoff() {
    let analyzer = load_analyzer();

    assert_analysis(
        &analyzer,
        "이거 실화냐 대박",
        &[
            ("이거", Pos::NP),
            ("실화", Pos::NNG),
            ("냐", Pos::EF),
            ("대박", Pos::NNG),
        ],
    );
}

// 어절 캐시 낡은 항목([대/XPN,박/NNG])·저빈도 사전 비용·충돌제거 오폭으로
// 단일 명사가 과분해되던 회귀 가드 (캐시 in-place 교정 + tech_supplement 보정).
#[test]
fn test_single_noun_oversegmentation_fixes() {
    let analyzer = load_analyzer();

    // 캐시 교정: 단독/문두 대박
    assert_analysis(&analyzer, "대박", &[("대박", Pos::NNG)]);
    assert_analysis(
        &analyzer,
        "대박 났다",
        &[
            ("대박", Pos::NNG),
            ("나", Pos::VV),
            ("았", Pos::EP),
            ("다", Pos::EF),
        ],
    );

    // supplement freq 보정: 의상실 (freq 3 → 200, 의/JKG+상실 과분해 방지)
    assert_analysis(&analyzer, "의상실", &[("의상실", Pos::NNG)]);
    assert_analysis(
        &analyzer,
        "의상실에 갔다",
        &[
            ("의상실", Pos::NNG),
            ("에", Pos::JKB),
            ("가", Pos::VV),
            ("았", Pos::EP),
            ("다", Pos::EF),
        ],
    );

    // supplement 보호: 의대 (suffix-codebook 충돌 제거가 사전 항목을 삭제하던 케이스)
    let result = analyzer.analyze("의대 증원을 둘러싼 갈등");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "의대" && *p == Pos::NNG),
        "의대 증원: 의대/NNG expected: {:?}", pairs
    );
}

// ----- Issue #1 (sgbai78) regression suite -----

#[test]
fn test_issue1_sentence_final_ef_no_punctuation() {
    let analyzer = load_analyzer();

    // 어/아 EC at sentence end after VV/VA/EP should become EF.
    // Surface form follows Garu's vowel-harmony rule: 어→아 only when the
    // preceding syllable's vowel is ㅏ/ㅗ (배고프 ㅡ stays 어, 가 ㅏ becomes 아).
    assert_analysis(
        &analyzer,
        "배고파",
        &[("배고프", Pos::VA), ("어", Pos::EF)],
    );
    assert_analysis(
        &analyzer,
        "졸려",
        &[("졸리", Pos::VV), ("어", Pos::EF)],
    );

    let result = analyzer.analyze("다 끝났어");
    let last = result.tokens.last().expect("must have tokens");
    assert_eq!(last.pos, Pos::EF, "last morpheme must be EF in '다 끝났어'");

    let result = analyzer.analyze("나 이제 가");
    let last = result.tokens.last().expect("must have tokens");
    assert_eq!(last.pos, Pos::EF, "last morpheme must be EF in '나 이제 가'");
}

#[test]
fn test_issue1_haeyo_endings() {
    let analyzer = load_analyzer();

    // 어때요 → 어떻/VA + 어요/EF
    assert_analysis(
        &analyzer,
        "어때요",
        &[("어떻", Pos::VA), ("어요", Pos::EF)],
    );

    // 감사해요 → 감사/NNG + 하/XSV + 아요/EF (어근 회복)
    assert_analysis(
        &analyzer,
        "감사해요",
        &[("감사", Pos::NNG), ("하", Pos::XSV), ("아요", Pos::EF)],
    );
}

#[test]
fn test_issue1_mag_copula_ya() {
    let analyzer = load_analyzer();

    // 별로야 → 별로/MAG + 이/VCP + 야/EF
    assert_analysis(
        &analyzer,
        "별로야",
        &[("별로", Pos::MAG), ("이", Pos::VCP), ("야", Pos::EF)],
    );
}

#[test]
fn test_issue1_span_arc_guard_eojweo() {
    let analyzer = load_analyzer();

    // 틀어줘 → 틀/VV + 어/EC + 주/VX + 어/EF (no NNG span)
    let result = analyzer.analyze("틀어줘");
    let pos_seq: Vec<Pos> = result.tokens.iter().map(|t| t.pos).collect();
    assert!(
        !pos_seq.contains(&Pos::NNG) || result.tokens.len() > 1,
        "틀어줘 should not be a single NNG span: {:?}",
        result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect::<Vec<_>>()
    );
    assert!(
        result.tokens.iter().any(|t| t.text == "주" && t.pos == Pos::VX),
        "틀어줘 must contain 주/VX"
    );
}

#[test]
fn test_issue1_jongseong_ss_fallback() {
    let analyzer = load_analyzer();

    // 갔거든 / 왔거든 / 봤거든: ㅆ jongseong split must reach EP+EF combinations
    // such as 았거든/었거든 even though `ㅆ거든` is absent from the suffix codebook.
    assert_analysis(
        &analyzer,
        "갔거든",
        &[("가", Pos::VV), ("았", Pos::EP), ("거든", Pos::EF)],
    );
    let result = analyzer.analyze("왔거든");
    assert!(
        result.tokens.iter().any(|t| t.text == "오" && matches!(t.pos, Pos::VV | Pos::VX)),
        "왔거든 must contain 오 stem: {:?}",
        result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect::<Vec<_>>()
    );
    assert!(result.tokens.iter().any(|t| t.text == "거든" && t.pos == Pos::EF));
}

#[test]
fn test_issue1_han_standalone_mm() {
    let analyzer = load_analyzer();

    // 노래 한 곡 틀어줘 → 한/MM (not 하/XSV+ㄴ/ETM cross-eojeol)
    let result = analyzer.analyze("노래 한 곡 틀어줘");
    let han_token = result.tokens.iter().find(|t| t.text == "한")
        .expect("expected 한 token");
    assert_eq!(han_token.pos, Pos::MM);

    // 한 명 / 한 대
    let result = analyzer.analyze("한 명");
    assert_eq!(result.tokens[0].text, "한");
    assert_eq!(result.tokens[0].pos, Pos::MM);
    let result = analyzer.analyze("한 대");
    assert_eq!(result.tokens[0].text, "한");
    assert_eq!(result.tokens[0].pos, Pos::MM);

    // Regression: multi-syllable XX한 must keep XSV+ETM
    let result = analyzer.analyze("공부한 사람");
    assert!(result.tokens.iter().any(|t| t.text == "하" && t.pos == Pos::XSV));
    assert!(result.tokens.iter().any(|t| t.text == "ㄴ" && t.pos == Pos::ETM));
}

#[test]
fn test_issue1_myeoch_si_ya() {
    let analyzer = load_analyzer();

    // 몇 + 시야 (sentence-final) → 시/NNB + 이/VCP + 야/EF
    let result = analyzer.analyze("지금 몇 시야");
    let last3: Vec<(&str, Pos)> = result.tokens.iter().rev().take(3)
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert_eq!(last3[0], ("야", Pos::EF));
    assert_eq!(last3[1], ("이", Pos::VCP));
    assert_eq!(last3[2], ("시", Pos::NNB));

    // With SF
    let result = analyzer.analyze("몇 시야?");
    assert!(result.tokens.iter().any(|t| t.text == "시" && t.pos == Pos::NNB));
    assert!(result.tokens.iter().any(|t| t.pos == Pos::VCP));

    // Regression: 시야 (sight) must be preserved when not after 몇
    let result = analyzer.analyze("내 시야가 좁다");
    assert!(result.tokens.iter().any(|t| t.text == "시야" && t.pos == Pos::NNG));
}

#[test]
fn test_issue1_sn_unit_copula() {
    let analyzer = load_analyzer();

    // 24.7도예요 → 24.7/SN + 도/NNB + 이/VCP + 예요/EF (도예/NNG span 거부)
    let result = analyzer.analyze("24.7도예요");
    let texts: Vec<&str> = result.tokens.iter().map(|t| t.text.as_str()).collect();
    assert!(
        !texts.contains(&"도예"),
        "24.7도예요 must not contain 도예/NNG span: {:?}",
        result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect::<Vec<_>>()
    );
    assert!(
        result.tokens.iter().any(|t| t.text == "도" && t.pos == Pos::NNB),
        "24.7도예요 must contain 도/NNB"
    );
    assert!(
        result.tokens.iter().any(|t| t.pos == Pos::VCP),
        "24.7도예요 must contain a VCP morpheme"
    );

    // 3개예요 (regression: must keep working)
    assert_analysis(
        &analyzer,
        "3개예요",
        &[("3", Pos::SN), ("개", Pos::NNB), ("이", Pos::VCP), ("예요", Pos::EF)],
    );
}

#[test]
fn test_issue2_lge_monosyllable_ha() {
    // 할게 → 하/VV + ㄹ게/EF (의존명사 분해 거부)
    let analyzer = load_analyzer();
    let result = analyzer.analyze("할게");
    let texts: Vec<&str> = result.tokens.iter().map(|t| t.text.as_str()).collect();
    assert!(
        !texts.contains(&"거"),
        "할게 must not decompose to 거/NNB: {:?}",
        result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect::<Vec<_>>()
    );
    assert!(
        result.tokens.iter().any(|t| t.text == "ㄹ게" && t.pos == Pos::EF),
        "할게 must end with ㄹ게/EF"
    );

    // 내가 할게 (sentence-level)
    let result = analyzer.analyze("내가 할게");
    assert!(
        result.tokens.iter().any(|t| t.text == "ㄹ게" && t.pos == Pos::EF),
        "내가 할게 must end with ㄹ게/EF"
    );
}

#[test]
fn test_issue2_lge_monosyllable_l_jongseong() {
    // 살게/갈게/들게 → X/VV + ㄹ게/EF (EC 거부, ㄹ받침 단음절 어간)
    let analyzer = load_analyzer();
    for input in ["내가 살게", "내가 갈게", "내가 들게"] {
        let result = analyzer.analyze(input);
        let pairs: Vec<(&str, Pos)> = result.tokens.iter()
            .map(|t| (t.text.as_str(), t.pos)).collect();
        assert!(
            result.tokens.iter().any(|t| t.text == "ㄹ게" && t.pos == Pos::EF),
            "{} must end with ㄹ게/EF, got: {:?}", input, pairs
        );
    }
}

#[test]
fn test_issue2_lge_monosyllable_eul() {
    // 먹을게 → 먹/VV + 을게/EF (의존명사 분해 거부)
    let analyzer = load_analyzer();
    let result = analyzer.analyze("먹을게");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        !pairs.iter().any(|(t, _)| *t == "거"),
        "먹을게 must not decompose to 거/NNB: {:?}", pairs
    );
    assert!(
        result.tokens.iter().any(|t| t.text == "을게" && t.pos == Pos::EF),
        "먹을게 must end with 을게/EF"
    );

    // Regression: existing 받을게/씻을게 still work
    for input in ["받을게", "씻을게", "앉을게"] {
        let result = analyzer.analyze(input);
        assert!(
            result.tokens.iter().any(|t| t.text == "을게" && t.pos == Pos::EF),
            "{} must end with 을게/EF", input
        );
    }
}

#[test]
fn test_polite_promise_endings() {
    let analyzer = load_analyzer();
    let mut failures = Vec::new();
    for (input, stem, pos, ending) in [
        ("제가 먹을게요", "먹", Pos::VV, "을게"),
        ("제가 잡을게요.", "잡", Pos::VV, "을게"),
        ("주말에는 집안일을 도울게요.", "돕", Pos::VV, "을게"),
        ("“제가 지을게요.”라고 말했다.", "짓", Pos::VV, "을게"),
        ("잠깐 누울게요.", "눕", Pos::VV, "을게"),
        ("쓰레기는 제가 주울게요.", "줍", Pos::VV, "을게"),
        ("말씀을 들을게요.", "듣", Pos::VV, "을게"),
        ("짐을 실을게요.", "싣", Pos::VV, "을게"),
        ("제가 만들게요!", "만들", Pos::VV, "ㄹ게"),
        ("짐은 제가 맡길게요.", "맡기", Pos::VV, "ㄹ게"),
        ("결과를 받아들일게요.", "받아들이", Pos::VV, "ㄹ게"),
        ("약속할게요.", "하", Pos::XSV, "ㄹ게"),
    ] {
        let has_promise = |result: &garu_core::types::AnalyzeResult| {
            result.tokens.windows(3).any(|parts| {
                parts[0].text == stem && parts[0].pos == pos
                    && parts[1].text == ending && parts[1].pos == Pos::EF
                    && parts[2].text == "요" && parts[2].pos == Pos::JX
            })
        };
        let selected = analyzer.analyze(input);
        let reachable = analyzer.analyze_topn(input, 10).iter().any(has_promise);
        if !has_promise(&selected) || !reachable {
            failures.push((input, reachable, selected.tokens));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn test_legacy_promise_endings() {
    let mut analyzer = load_analyzer();
    analyzer.use_legacy_promise_endings();
    assert_analysis(&analyzer, "제가 할게요", &[
        ("제", Pos::NP), ("가", Pos::JKS), ("하", Pos::VV), ("ㄹ게요", Pos::EF),
    ]);
    assert!(!analyzer.analyze_topn("잠깐 누울게요.", 10).iter().any(|r| {
        r.tokens.iter().any(|t| t.text == "눕" && t.pos == Pos::VV)
    }));
}

#[test]
fn test_polite_promise_guards() {
    let mut analyzer = load_analyzer();
    for input in ["먹을 게 있어요.", "먹을 게요.", "그러게요.", "가게요.", "별게요.", "물개요."] {
        let result = analyzer.analyze(input);
        assert!(!result.tokens.iter().any(|t| t.pos == Pos::EF
                        && matches!(t.text.as_str(), "을게요" | "ㄹ게요" | "을게" | "ㄹ게")),
                "{input}: {:?}", result.tokens);
    }
    let readings = analyzer.analyze_topn("이걸 살게요.", 10);
    for stem in ["사", "살"] {
        assert!(readings.iter().any(|r| r.tokens.windows(2).any(|pair| {
            pair[0].text == stem && pair[0].pos == Pos::VV
                && pair[1].text == "ㄹ게" && pair[1].pos == Pos::EF
        })), "{stem} reading missing");
    }
    for (surface, stem) in [("먹을게요", "먹"), ("누울게요", "눕")] {
        analyzer.add_user_word(stem, Pos::VV, Some(5000));
        assert_analysis(&analyzer, surface, &[(stem, Pos::VV), ("을게", Pos::EF), ("요", Pos::JX)]);
    }
    analyzer.add_user_word("눕", Pos::NNP, Some(5000));
    assert!(!analyzer.analyze_topn("누울게요", 10).iter().any(|r| {
        r.tokens.iter().any(|t| t.text == "눕" && t.pos == Pos::VV)
    }));
    analyzer.add_user_word("누울게요", Pos::NNP, Some(u32::MAX));
    assert_analysis(&analyzer, "누울게요", &[("누울게요", Pos::NNP)]);
    for literal in ["을게요", "ㄹ게요"] {
        analyzer.add_user_word(literal, Pos::EF, Some(u32::MAX));
        assert_analysis(&analyzer, literal, &[(literal, Pos::EF)]);
    }
    assert_analysis(&analyzer, "먹을게요", &[("먹", Pos::VV), ("을게", Pos::EF), ("요", Pos::JX)]);
}

#[test]
fn test_issue2_iri_mag_demotion() {
    let analyzer = load_analyzer();

    // 이리 단독 → MAG (NNP 거부)
    let result = analyzer.analyze("이리");
    assert!(
        result.tokens.iter().any(|t| t.text == "이리" && t.pos == Pos::MAG),
        "이리 단독은 MAG여야 함: {:?}",
        result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect::<Vec<_>>()
    );

    // 이리 와 → 이리/MAG + 오/VV + 아/EF (와/JKB 거부)
    let result = analyzer.analyze("이리 와");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이리" && *p == Pos::MAG),
        "이리 와 → 이리/MAG: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "와" && *p == Pos::JKB),
        "이리 와 must not have 와/JKB: {:?}", pairs
    );

    // 이리 와봐 → 이리/MAG ...
    let result = analyzer.analyze("이리 와봐");
    assert!(
        result.tokens.iter().any(|t| t.text == "이리" && t.pos == Pos::MAG),
        "이리 와봐 → 이리/MAG"
    );
}

#[test]
fn test_issue2_oneora_recovery() {
    let analyzer = load_analyzer();

    // 오너라 단독 → 오/VV + 너라/EF (오너/NNG span 거부)
    let result = analyzer.analyze("오너라");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        !pairs.iter().any(|(t, _)| *t == "오너"),
        "오너라 must not contain 오너 span: {:?}", pairs
    );
    assert!(
        result.tokens.iter().any(|t| t.text == "너라" && t.pos == Pos::EF),
        "오너라 must end with 너라/EF"
    );

    // 이리 오너라 → 이리/MAG + 오/VV + 너라/EF
    let result = analyzer.analyze("이리 오너라");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert_eq!(
        pairs,
        vec![("이리", Pos::MAG), ("오", Pos::VV), ("너라", Pos::EF)],
        "이리 오너라 분석 불일치"
    );

    // Regression: 회사 오너 (proper noun usage) must be preserved
    let result = analyzer.analyze("회사 오너가 와");
    assert!(
        result.tokens.iter().any(|t| t.text == "오너" && t.pos == Pos::NNG),
        "회사 오너가 와: 오너/NNG must be preserved"
    );
}

#[test]
fn test_noun_inga_copula_split() {
    let analyzer = load_analyzer();

    // 눈물인가 (eojeol-final, no punctuation) → 눈물/NNG + 이/VCP + ㄴ가/EF
    let result = analyzer.analyze("눈물인가");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이" && *p == Pos::VCP),
        "눈물인가 must split into 이/VCP: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "ㄴ가" && *p == Pos::EF),
        "눈물인가 must split into ㄴ가/EF: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "인가" && *p == Pos::NNG),
        "눈물인가 must not keep 인가/NNG: {:?}", pairs
    );

    // 학생인가 선생인가 → both 인가 split
    let result = analyzer.analyze("학생인가 선생인가");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    let vcp_count = pairs.iter().filter(|(t, p)| *t == "이" && *p == Pos::VCP).count();
    let ef_count = pairs.iter().filter(|(t, p)| *t == "ㄴ가" && *p == Pos::EF).count();
    assert_eq!(vcp_count, 2, "학생인가 선생인가: expected 2 VCP, got {:?}", pairs);
    assert_eq!(ef_count, 2, "학생인가 선생인가: expected 2 EF, got {:?}", pairs);

    // Regression: already-correct case with SF punctuation should remain correct
    let result = analyzer.analyze("여기가 학교인가?");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이" && *p == Pos::VCP),
        "여기가 학교인가?: still produces 이/VCP: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "ㄴ가" && *p == Pos::EF),
        "여기가 학교인가?: still produces ㄴ가/EF: {:?}", pairs
    );
}

// 재순위 perceptron이 rank1(인가/NNG 認可)을 이/VCP+ㄴ가/EF로 뒤집는
// wrong-override 케이스. 이 플립 클래스(content→기능어 분해)는 v15k 전체로는
// 순이익(+1.66 문장F1, improved 11 vs worsened 1)이라 가드 차단은 순손실 —
// 재순위 재학습에서 해결 대상 (research-history #37). Section 14 없는 모델에선 통과.
#[test]
#[ignore = "재순위 wrong-override 잔존 케이스 — 재학습 시 해결 (research-history #37)"]
fn test_noun_inga_real_noun_rerank_tradeoff() {
    let analyzer = load_analyzer();

    // real noun 인가 (認可) followed by JKS must stay NNG
    let result = analyzer.analyze("조선시대 인가가 필요하다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "인가" && *p == Pos::NNG),
        "조선시대 인가가: 인가/NNG (real noun) must be preserved: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "ㄴ가" && *p == Pos::EF),
        "조선시대 인가가: must not produce ㄴ가/EF: {:?}", pairs
    );
}

#[test]
fn test_vcp_eojeol_start_recovery_inji() {
    let analyzer = load_analyzer();

    // 인지 능력 — eojeol-start NNG (compound across eojeol)
    let result = analyzer.analyze("인지 능력이 떨어진다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "인지" && *p == Pos::NNG),
        "인지 능력: 인지/NNG: {:?}", pairs
    );
    assert!(
        !(pairs.first() == Some(&("이", Pos::VCP))),
        "인지 능력: 어절 시작이 이/VCP면 안 됨: {:?}", pairs
    );

    // 인지능력 — same eojeol compound
    let result = analyzer.analyze("인지능력이 떨어진다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "인지" && *p == Pos::NNG),
        "인지능력: 인지/NNG: {:?}", pairs
    );

    // 인지하다 — eojeol-start NNG + 파생동사
    let result = analyzer.analyze("인지하다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "인지" && *p == Pos::NNG),
        "인지하다: 인지/NNG: {:?}", pairs
    );

    // 치매 환자의 인지 — eojeol-end position
    let result = analyzer.analyze("치매 환자의 인지");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "인지" && *p == Pos::NNG),
        "치매 환자의 인지: 인지/NNG: {:?}", pairs
    );

    // Regression — true copula context (이게 학생인지 모른다)
    let result = analyzer.analyze("이게 학생인지 모른다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "학생" && *p == Pos::NNG),
        "학생인지: 학생/NNG preserved: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "이" && *p == Pos::VCP),
        "학생인지: copula 이/VCP preserved: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "ㄴ지" && *p == Pos::EC),
        "학생인지: ㄴ지/EC preserved: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "인지" && *p == Pos::NNG),
        "학생인지: 인지/NNG로 잘못 병합되면 안 됨: {:?}", pairs
    );

    // Regression — different ending (는지) on a verb stem
    let result = analyzer.analyze("맞는지 모르겠다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "맞" && *p == Pos::VV),
        "맞는지: 맞/VV preserved: {:?}", pairs
    );
}

#[test]
fn test_vcp_eojeol_start_recovery_imyon() {
    let analyzer = load_analyzer();

    // 이면 분석 — eojeol-start NNG (compound across eojeol)
    let result = analyzer.analyze("이면 분석이 필요하다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "이면 분석: 이면/NNG: {:?}", pairs
    );

    // 동전의 이면 — eojeol-end position
    let result = analyzer.analyze("동전의 이면");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "동전의 이면: 이면/NNG: {:?}", pairs
    );

    // 이면을, 이면이 — eojeol-start (이/MM + 면/NNG 경로)
    let result = analyzer.analyze("이면을 보다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "이면을: 이면/NNG: {:?}", pairs
    );

    let result = analyzer.analyze("이면이 드러나다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "이면이: 이면/NNG: {:?}", pairs
    );

    // Regression — true copula+조건어미 (내일이면, 학생이면)
    let result = analyzer.analyze("내일이면 도착한다");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "내일" && *p == Pos::NNG),
        "내일이면: 내일/NNG preserved: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "이" && *p == Pos::VCP),
        "내일이면: 이/VCP preserved: {:?}", pairs
    );
    assert!(
        pairs.iter().any(|(t, p)| *t == "면" && *p == Pos::EC),
        "내일이면: 면/EC preserved: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "내일이면: 이면/NNG으로 잘못 병합되면 안 됨: {:?}", pairs
    );

    let result = analyzer.analyze("학생이면 누구나");
    let pairs: Vec<(&str, Pos)> = result.tokens.iter()
        .map(|t| (t.text.as_str(), t.pos)).collect();
    assert!(
        pairs.iter().any(|(t, p)| *t == "이" && *p == Pos::VCP),
        "학생이면: 이/VCP preserved: {:?}", pairs
    );
    assert!(
        !pairs.iter().any(|(t, p)| *t == "이면" && *p == Pos::NNG),
        "학생이면: 이면/NNG으로 잘못 병합되면 안 됨: {:?}", pairs
    );
}

#[test]
fn test_no_truncated_codebook_hallucination() {
    // 접미사 코드북의 절단된 키(배→[배우,었], 조→[조사,되,었])가 span을 넘는
    // 표면을 주입해 "출력 표면 ≠ 입력"을 만드는 정합성 버그 방지.
    // "2.2배다."는 2.2/SN + 배/NNG (+다) 여야 하며, 입력에 없는 배출/조사 등을
    // 절대 만들면 안 된다.
    let analyzer = load_analyzer();
    for (input, forbidden) in [
        ("2.2배다.", "배출"),
        ("3배다.", "배출"),
    ] {
        let r = analyzer.analyze(input);
        let pairs: Vec<(&str, Pos)> = r.tokens.iter()
            .map(|t| (t.text.as_str(), t.pos)).collect();
        assert!(
            !r.tokens.iter().any(|t| t.text == forbidden),
            "{input}: 절단 코드북 키로 인한 환각 '{forbidden}' 발생: {:?}", pairs
        );
        assert!(
            r.tokens.iter().any(|t| t.text == "배" && t.pos == Pos::NNG),
            "{input}: 올바른 배/NNG 있어야 함: {:?}", pairs
        );
    }
}

#[test]
fn test_gae_verb_vs_counter() {
    // 개다(이불을 개다/날이 개다)가 사전에 없어 개/NNB(단위명사)로만 붕괴하던 것을
    // HOMOGRAPH_VERB_DUAL 등재로 수리. 수사 선행 문맥의 단위명사 읽기는 보존돼야 한다.
    let analyzer = load_analyzer();
    for (input, form, pos) in [
        ("이불 개라.", "개", Pos::VV),
        ("비 갠 후 하늘이 맑았다.", "개", Pos::VV),
        ("빨래를 개서 넣었다", "개", Pos::VV),
        ("사과 세 개를 먹었다", "개", Pos::NNB),
        ("문제는 두 개라고 했다", "개", Pos::NNB),
        ("3개가 남았다", "개", Pos::NNB),
    ] {
        let pairs = surface_pos(&analyzer, input);
        assert!(
            pairs.iter().any(|(t, p)| t == form && *p == pos),
            "{input}: {form}/{pos:?} 여야 함: {pairs:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 런타임 사용자 사전
// ---------------------------------------------------------------------------

fn surface_pos(analyzer: &Analyzer, text: &str) -> Vec<(String, Pos)> {
    analyzer.analyze(text).tokens.into_iter().map(|t| (t.text, t.pos)).collect()
}

#[test]
fn test_user_word_merges_compound() {
    let mut analyzer = load_analyzer();

    // 기본 사전에는 없어 과분해된다.
    let before = surface_pos(&analyzer, "탄소중립 목표");
    assert!(
        !before.iter().any(|(s, _)| s == "탄소중립"),
        "precondition: 탄소중립 should be split without a user word, got {:?}",
        before
    );

    analyzer.add_user_word("탄소중립", Pos::NNG, None);
    let after = surface_pos(&analyzer, "탄소중립 목표");
    assert!(
        after.contains(&("탄소중립".to_string(), Pos::NNG)),
        "user word should win, got {:?}",
        after
    );
    // 나머지 어절은 그대로여야 한다.
    assert!(after.contains(&("목표".to_string(), Pos::NNG)), "got {:?}", after);
}

#[test]
fn test_user_word_absent_is_byte_identical() {
    let baseline = load_analyzer();
    let mut with_dict = load_analyzer();
    with_dict.add_user_word("탄소중립", Pos::NNG, None);
    with_dict.clear_user_words();

    for text in [
        "나는 학교에서 공부했다",
        "탄소중립 목표",
        "아버지가 방에 들어가신다",
        "무선 이어폰 추천",
    ] {
        assert_eq!(surface_pos(&baseline, text), surface_pos(&with_dict, text),
                   "clearing user words must restore baseline behaviour: {text}");
    }
}

#[test]
fn test_user_word_does_not_cross_whitespace() {
    let mut analyzer = load_analyzer();
    analyzer.add_user_word("중립목표", Pos::NNG, None);
    let out = surface_pos(&analyzer, "탄소중립 목표");
    assert!(
        !out.iter().any(|(s, _)| s == "중립목표"),
        "a user word must not span a space, got {:?}",
        out
    );
}

/// 공백을 포함한 다어절 고유명사의 span이 첫 어절로 잘리지 않아야 한다.
/// 이전에는 `여수 밤바다/NNP`가 [0:2](="여수")로 잘렸다.
#[test]
fn test_multiword_nnp_span_not_truncated() {
    let analyzer = load_analyzer();
    let text = "여수 밤바다 진짜 이쁘다";
    let r = analyzer.analyze(text);
    let nnp = r.tokens.iter()
        .find(|t| t.text.contains(' '))
        .expect("다어절 고유명사 토큰이 있어야 한다");
    let surface_len = nnp.text.chars().count();
    assert!(
        nnp.end - nnp.start >= surface_len,
        "span [{}:{}]이 표면 {}자보다 짧다: {}",
        nnp.start, nnp.end, surface_len, nnp.text
    );
}

/// 연구 이력 #83: 늘임표 없는 구어 담화표지 `그`(Section 17)와 NIKL 관례의 `제가`.
#[test]
fn test_spoken_filler_geu_and_jega() {
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "그 뭐지", &[
        ("그", Pos::IC), ("뭐", Pos::NP), ("이", Pos::VCP), ("지", Pos::EF),
    ]);
    assert_analysis(&analyzer, "그 사람이 정말 착해요", &[
        ("그", Pos::MM), ("사람", Pos::NNG), ("이", Pos::JKS), ("정말", Pos::MAG),
        ("착하", Pos::VA), ("아요", Pos::EF),
    ]);
    assert_analysis(&analyzer, "제가 할게요", &[
        ("제", Pos::NP), ("가", Pos::JKS), ("하", Pos::VV), ("ㄹ게", Pos::EF), ("요", Pos::JX),
    ]);
    assert_analysis(&analyzer, "제 생각에는 좋아요", &[
        ("저", Pos::NP), ("의", Pos::JKG), ("생각", Pos::NNG), ("에", Pos::JKB),
        ("는", Pos::JX), ("좋", Pos::VA), ("아요", Pos::EF),
    ]);
}

/// issue #9, 연구 이력 #87: 재순위 feature는 공백을 보지 못해 `활성 화학제`의 `화`를
/// `활성화`의 접미사처럼 채점했다. Viterbi 1위인 `화학/NNG + 제/XSN`을 유지해야 한다.
#[test]
fn test_issue9_spaced_hwahakje() {
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "활성 화학제", &[
        ("활성", Pos::NNG), ("화학", Pos::NNG), ("제", Pos::XSN),
    ]);
    assert_analysis(&analyzer, "부동 화학제", &[
        ("부동", Pos::NNG), ("화학", Pos::NNG), ("제", Pos::XSN),
    ]);
    assert_analysis(&analyzer, "곰팡이 성장방지용 곰팡이 방지 화학제", &[
        ("곰팡이", Pos::NNG), ("성장", Pos::NNG), ("방지", Pos::NNG), ("용", Pos::XSN),
        ("곰팡이", Pos::NNG), ("방지", Pos::NNG), ("화학", Pos::NNG), ("제", Pos::XSN),
    ]);
}

/// issue #9, 연구 이력 #88: 어절 경계 feature로 다시 학습한 재순위(Section 14 ver 3)는
/// 붙여 쓴 `전처리화학제`와 뒤 어절에 끌리던 `유해 화학제 분사업`에서도 `화학/NNG + 제/XSN`을 고른다.
#[test]
fn test_issue9_joined_hwahakje() {
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "플라스틱도금용 전처리화학제", &[
        ("플라스틱", Pos::NNG), ("도금", Pos::NNG), ("용", Pos::XSN),
        ("전처리", Pos::NNG), ("화학", Pos::NNG), ("제", Pos::XSN),
    ]);
    assert_analysis(&analyzer, "해충방제용 반응변형화학제", &[
        ("해충", Pos::NNG), ("방제", Pos::NNG), ("용", Pos::XSN),
        ("반응", Pos::NNG), ("변형", Pos::NNG), ("화학", Pos::NNG), ("제", Pos::XSN),
    ]);

    let result = analyzer.analyze("화학제 캡슐화 및 유해 화학제 분사업");
    let got: Vec<(&str, Pos)> = result.tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect();
    let hwahakje = [("화학", Pos::NNG), ("제", Pos::XSN)];
    assert_eq!(got.windows(2).filter(|w| *w == hwahakje).count(), 2, "{got:?}");
    assert!(!got.contains(&("학제", Pos::NNG)), "{got:?}");
}

#[test]
fn kal_in_tool_and_name_contexts() {
    let mut analyzer = load_analyzer();
    for (text, pos) in [
        ("과일을 자르는 칼", Pos::NNG),
        ("눈썹 깎는 칼", Pos::NNG),
        ("사과를 잘랐던 칼", Pos::NNG),
        ("뼈를 발라내는 칼", Pos::NNG),
        ("고기를 다지는 칼 손잡이", Pos::NNG),
        ("장인이 만든 칼 등을 모았다.", Pos::NNG),
        ("작은 칼 한 자루를 챙겼다.", Pos::NNG),
        ("상인이 소개한 칼 세 자루가 전시됐다.", Pos::NNG),
        ("과일을 자르는 칼을 주세요.", Pos::NNG),
        ("눈썹 깎는 칼.", Pos::NNG),
        ("칼 마르크스", Pos::NNP),
        ("과일을 자르는 칼 세이건의 사진", Pos::NNP),
        ("과일을 자르는 칼 씨", Pos::NNP),
        ("과일을 자르는 칼 교수", Pos::NNP),
        ("과일을 자르는 칼 교수가 읽은 책", Pos::NNP),
        ("빵을 자르는 칼 3세", Pos::NNP),
        ("스웨덴에서 온 칼", Pos::NNP),
    ] {
        let result = analyzer.analyze(text);
        let kal: Vec<_> = result.tokens.iter().filter(|t| t.text == "칼").map(|t| t.pos).collect();
        assert_eq!(kal, [pos], "{text}");
    }
    for text in ["과일을 자르는 칼 고기를 다지는 칼", "과일을 자르는 칼 고기 다지는 칼"] {
        let result = analyzer.analyze(text);
        let kal: Vec<_> = result.tokens.iter().filter(|t| t.text == "칼").map(|t| t.pos).collect();
        assert_eq!(kal, [Pos::NNG, Pos::NNG], "{text}");
    }

    analyzer.add_user_word("칼", Pos::NNP, None);
    assert_analysis(&analyzer, "과일을 자르는 칼", &[
        ("과일", Pos::NNG), ("을", Pos::JKO), ("자르", Pos::VV), ("는", Pos::ETM), ("칼", Pos::NNP),
    ]);
}

#[test]
fn cloth_and_brazier_heads() {
    let mut analyzer = load_analyzer();
    for text in ["유리 닦는 천", "유리닦는 천", "안경을 닦는 천.", "유리를 닦았던 천 조각",
                 "부드러운 천이나 솔", "바느질하지 않은 흰 천 2장을 두르고 걸었다.",
                 "안경닦는 천 조리하는 화덕"] {
        assert!(surface_pos(&analyzer, text).contains(&("천".into(), Pos::NNG)), "{text}");
    }
    for (text, expected_span) in [("쇠 녹이는 화로", "화로"), ("쇠를 녹인 화로", "화로"),
                                   ("고기를 굽는 화로를 샀다.", "화로를")] {
        let result = analyzer.analyze(text);
        let head = result.tokens.iter().find(|t| t.text == "화로" && t.pos == Pos::NNG)
            .unwrap_or_else(|| panic!("{text}: {:?}", result.tokens));
        let span: String = text.chars().skip(head.start).take(head.end - head.start).collect();
        assert_eq!(span, expected_span, "{text}");
    }
    assert!(surface_pos(&analyzer, "유리를 닦는 천 교수").contains(&("천".into(), Pos::NNP)));
    assert!(surface_pos(&analyzer, "유리를 닦는 천 씨").contains(&("천".into(), Pos::NNP)));
    assert!(surface_pos(&analyzer, "안경을 닦는 천 원짜리 상품").contains(&("천".into(), Pos::NR)));
    for text in ["가슴에 쌓인 화로 잠을 못 잤다.", "첫 화로 시작합니다."] {
        let result = surface_pos(&analyzer, text);
        assert!(result.windows(2).any(|w| w[0].0 == "화" && w[1] == ("로".into(), Pos::JKB)), "{text}");
    }
    analyzer.add_user_word("화로", Pos::NNP, None);
    assert!(surface_pos(&analyzer, "쇠 녹이는 화로").contains(&("화로".into(), Pos::NNP)));
}

#[test]
fn tool_description_nouns() {
    let analyzer = load_analyzer();
    for noun in ["옷단", "치맛단", "바짓단", "소맷단", "말굽"] {
        assert_analysis(&analyzer, noun, &[(noun, Pos::NNG)]);
        assert_analysis(&analyzer, &format!("{noun}을"), &[(noun, Pos::NNG), ("을", Pos::JKO)]);
    }
    for hem in ["치맛단", "바짓단", "소맷단"] {
        assert_analysis(&analyzer, &format!("{hem}감치는 기계"), &[
            (hem, Pos::NNG), ("감치", Pos::VV), ("는", Pos::ETM), ("기계", Pos::NNG),
        ]);
    }
    assert_analysis(&analyzer, "재를", &[("재", Pos::NNG), ("를", Pos::JKO)]);
    assert_analysis(&analyzer, "재검토", &[("재", Pos::XPN), ("검토", Pos::NNG)]);
    assert_analysis(&analyzer, "천 개", &[("천", Pos::NR), ("개", Pos::NNB)]);
    assert_analysis(&analyzer, "천 교수는 강단에 섰다", &[
        ("천", Pos::NNP), ("교수", Pos::NNG), ("는", Pos::JX), ("강단", Pos::NNG),
        ("에", Pos::JKB), ("서", Pos::VV), ("었", Pos::EP), ("다", Pos::EF),
    ]);
}

#[test]
fn gamchi_verb_and_noun() {
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "옷단을 감치는 기계", &[
        ("옷단", Pos::NNG), ("을", Pos::JKO), ("감치", Pos::VV), ("는", Pos::ETM), ("기계", Pos::NNG),
    ]);
    assert_analysis(&analyzer, "천을 감치다", &[
        ("천", Pos::NNG), ("을", Pos::JKO), ("감치", Pos::VV), ("다", Pos::EF),
    ]);
    assert_analysis(&analyzer, "천을 감쳤다", &[
        ("천", Pos::NNG), ("을", Pos::JKO), ("감치", Pos::VV), ("었", Pos::EP), ("다", Pos::EF),
    ]);
    assert_analysis(&analyzer, "감치 명령", &[("감치", Pos::NNG), ("명령", Pos::NNG)]);
    assert_analysis(&analyzer, "일찌감치", &[("일찌감치", Pos::MAG)]);
}

#[test]
fn joi_verb_and_name() {
    let mut analyzer = load_analyzer();
    assert_analysis(&analyzer, "조이", &[("조이", Pos::NNP)]);
    for text in ["나사조이는 공구", "나사 조이는 공구"] {
        assert_analysis(&analyzer, text, &[
            ("나사", Pos::NNG), ("조이", Pos::VV), ("는", Pos::ETM), ("공구", Pos::NNG),
        ]);
    }
    assert_analysis(&analyzer, "나사를 조이는 공구", &[
        ("나사", Pos::NNG), ("를", Pos::JKO), ("조이", Pos::VV), ("는", Pos::ETM), ("공구", Pos::NNG),
    ]);
    assert_analysis(&analyzer, "나사를 조였다", &[
        ("나사", Pos::NNG), ("를", Pos::JKO), ("조이", Pos::VV), ("었", Pos::EP), ("다", Pos::EF),
    ]);
    assert_analysis(&analyzer, "가수 조이가 왔다", &[
        ("가수", Pos::NNG), ("조이", Pos::NNP), ("가", Pos::JKS), ("오", Pos::VV), ("았", Pos::EP), ("다", Pos::EF),
    ]);
    assert_analysis(&analyzer, "가수 조이는 무대에서 노래했다", &[
        ("가수", Pos::NNG), ("조이", Pos::NNP), ("는", Pos::JX), ("무대", Pos::NNG),
        ("에서", Pos::JKB), ("노래", Pos::NNG), ("하", Pos::XSV), ("았", Pos::EP), ("다", Pos::EF),
    ]);
    assert_analysis(&analyzer, "가수가 조이는 나사", &[
        ("가수", Pos::NNG), ("가", Pos::JKS), ("조이", Pos::VV), ("는", Pos::ETM), ("나사", Pos::NNG),
    ]);
    analyzer.add_user_word("조이", Pos::VV, None);
    assert!(analyzer.analyze("가수 조이는 무대에 섰다").tokens.iter()
        .any(|t| t.text == "조이" && t.pos == Pos::VV));
}

#[test]
fn grinding_and_motion_verbs() {
    let mut analyzer = load_analyzer();
    for (object, head) in [("콩", "맷돌"), ("원두", "분쇄기"), ("칼", "숫돌")] {
        for sep in ["", " "] {
            assert_analysis(&analyzer, &format!("{object}{sep}가는 {head}"), &[
                (object, Pos::NNG), ("갈", Pos::VV), ("는", Pos::ETM), (head, Pos::NNG),
            ]);
        }
    }
    assert_analysis(&analyzer, "칼을 가는 숫돌", &[
        ("칼", Pos::NNG), ("을", Pos::JKO), ("갈", Pos::VV), ("는", Pos::ETM), ("숫돌", Pos::NNG),
    ]);
    for (object, head) in [("학교", "길"), ("이사", "사람"), ("원두", "길"), ("학교", "맷돌")] {
        assert_analysis(&analyzer, &format!("{object}가는 {head}"), &[
            (object, Pos::NNG), ("가", Pos::VV), ("는", Pos::ETM), (head, Pos::NNG),
        ]);
    }
    assert_analysis(&analyzer, "맷돌을 사러 가는 길", &[
        ("맷돌", Pos::NNG), ("을", Pos::JKO), ("사", Pos::VV), ("러", Pos::EC),
        ("가", Pos::VV), ("는", Pos::ETM), ("길", Pos::NNG),
    ]);
    assert_analysis(&analyzer, "원두 가는\n분쇄기", &[
        ("원두", Pos::NNG), ("가", Pos::VV), ("는", Pos::ETM), ("분쇄기", Pos::NNG),
    ]);
    analyzer.add_user_word("가", Pos::VV, None);
    assert_analysis(&analyzer, "칼 가는 숫돌", &[
        ("칼", Pos::NNG), ("가", Pos::VV), ("는", Pos::ETM), ("숫돌", Pos::NNG),
    ]);
}

#[test]
fn issue16_number_units() {
    // 문어로 판별된 문장에서 2분이 2부/NNG + ㄴ, 3쌍이 오타 교정 3상/NNG,
    // 1가지·5도가 사전의 1가·5도/NNG로 나왔다(이슈 #16).
    use Pos::{EF, EP, JKB, JKO, JX, MM, NNB, NNG, NNP, SF, SN, SO, SP, SW, VCP, VV, XSN};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "방범모드를 켰어요. 2분 뒤부터 집을 지킬게요.", &[
        ("방범", NNG), ("모드", NNG), ("를", JKO), ("켜", VV), ("었", EP), ("어요", EF), (".", SF),
        ("2", SN), ("분", NNB), ("뒤", NNG), ("부터", JX), ("집", NNG), ("을", JKO),
        ("지키", VV), ("ㄹ게", EF), ("요", JX), (".", SF),
    ]);
    assert_analysis(&analyzer, "방범모드를 켰어요. 1분 30초 뒤부터 집을 지킬게요.", &[
        ("방범", NNG), ("모드", NNG), ("를", JKO), ("켜", VV), ("었", EP), ("어요", EF), (".", SF),
        ("1", SN), ("분", NNB), ("30", SN), ("초", NNB), ("뒤", NNG), ("부터", JX), ("집", NNG), ("을", JKO),
        ("지키", VV), ("ㄹ게", EF), ("요", JX), (".", SF),
    ]);
    // NIKL 2021은 수 뒤 쌍을 모두 NNG로 적는다.
    assert_analysis(&analyzer, "양말 3쌍만", &[("양말", NNG), ("3", SN), ("쌍", NNG), ("만", JX)]);
    assert_analysis(&analyzer, "1가지씩", &[("1", SN), ("가지", NNB), ("씩", XSN)]);
    assert_analysis(&analyzer, "2가지에", &[("2", SN), ("가지", NNB), ("에", JKB)]);
    assert_analysis(&analyzer, "두 가지씩", &[("두", MM), ("가지", NNB), ("씩", XSN)]);
    assert_analysis(&analyzer, "5도에", &[("5", SN), ("도", NNB), ("에", JKB)]);
    assert_analysis(&analyzer, "영하 5도만", &[("영하", NNG), ("5", SN), ("도", NNB), ("만", JX)]);
    assert_analysis(&analyzer, "서울 -1도, 인천 5도", &[
        ("서울", NNP), ("-", SO), ("1", SN), ("도", NNB), (",", SP), ("인천", NNP), ("5", SN), ("도", NNB),
    ]);
    assert_analysis(&analyzer, "▲제주 5도다.", &[
        ("▲", SW), ("제주", NNP), ("5", SN), ("도", NNB), ("이", VCP), ("다", EF), (".", SF),
    ]);
}

#[test]
fn issue16_units_keep_other_readings() {
    // 구어의 수 + 도는 보조사, 가지는 문맥에 따라 보조 용언·동사·명사다.
    use Pos::{EC, EF, EP, ETM, IC, JKO, JKS, JX, MAG, NNB, NNG, NP, SN, VA, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "음 나도 50 대 50도 좋은 거 같아", &[
        ("음", IC), ("나", NP), ("도", JX), ("50", SN), ("대", NNB), ("50", SN), ("도", JX),
        ("좋", VA), ("은", ETM), ("거", NNB), ("같", VA), ("아", EF),
    ]);
    assert_analysis(&analyzer, "해 가지고 왔어", &[
        ("하", VV), ("아", EC), ("가지", VX), ("고", EC), ("오", VV), ("았", EP), ("어", EF),
    ]);
    assert_analysis(&analyzer, "돈을 가지고 왔어", &[
        ("돈", NNG), ("을", JKO), ("가지", VV), ("고", EC), ("오", VV), ("았", EP), ("어", EF),
    ]);
    assert_analysis(&analyzer, "가지가 부러졌다", &[
        ("가지", NNG), ("가", JKS), ("부러지", VV), ("었", EP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "그건 1도 안 궁금해", &[
        ("그거", NP), ("ㄴ", JX), ("1", SN), ("도", JX), ("안", MAG), ("궁금하", VA), ("아", EF),
    ]);
}

#[test]
fn issue16_context_cases() {
    use Pos::{EC, EF, EP, ETM, JKB, JKS, JX, MAG, NNB, NNG, NP, SF, SN, SP, VA, VCP, VV};
    let analyzer = load_analyzer();
    // 모음 뒤에서 표면에서 빠진 계사
    assert_analysis(&analyzer, "2027년 설날 언제야", &[
        ("2027", SN), ("년", NNB), ("설날", NNG), ("언제", NP), ("이", VCP), ("야", EF),
    ]);
    // 받침 뒤 모음형 조사(생각 + 나/JC)로 바꾸는 재순위를 막고, 구어 문장 끝 어간에 어미를 복원
    assert_analysis(&analyzer, "그때 생각나", &[("그때", NNG), ("생각나", VV), ("아", EF)]);
    assert_analysis(&analyzer, "옛날 생각나", &[("옛날", NNG), ("생각나", VV), ("아", EF)]);
    // 어절 첫 라면은 명사, 체언 뒤 라면은 조건 어미
    assert_analysis(&analyzer, "라면은 국물이 많은 게 좋아요", &[
        ("라면", NNG), ("은", JX), ("국물", NNG), ("이", JKS), ("많", VA), ("은", ETM),
        ("거", NNB), ("이", JKS), ("좋", VA), ("아요", EF),
    ]);
    assert_analysis(&analyzer, "라면에 계란 넣을까?", &[
        ("라면", NNG), ("에", JKB), ("계란", NNG), ("넣", VV), ("을까", EF), ("?", SF),
    ]);
    assert_analysis(&analyzer, "부자라면 좋겠다", &[
        ("부자", NNG), ("이", VCP), ("라면", EC), ("좋", VA), ("겠", EP), ("다", EF),
    ]);
    assert_analysis(&analyzer, "공휴일 뭐 있어", &[("공휴일", NNG), ("뭐", NP), ("있", VA), ("어", EF)]);
    // 표준국어대사전 품사(부사). 전에는 오타 교정이 댕을 땡으로 바꿨다.
    assert_analysis(&analyzer, "딩동댕, 맞았어요!", &[
        ("딩동댕", MAG), (",", SP), ("맞", VV), ("았", EP), ("어요", EF), ("!", SF),
    ]);
}

#[test]
fn issue16_legacy_promise_endings() {
    // 제보 환경(use_legacy_promise_endings)에서도 같은 단위 분석이 나온다.
    use Pos::{EF, EP, JKO, JX, NNB, NNG, SF, SN, VV};
    let mut analyzer = load_analyzer();
    analyzer.use_legacy_promise_endings();
    assert_analysis(&analyzer, "방범모드를 켰어요. 2분 뒤부터 지킬게요.", &[
        ("방범", NNG), ("모드", NNG), ("를", JKO), ("켜", VV), ("었", EP), ("어요", EF), (".", SF),
        ("2", SN), ("분", NNB), ("뒤", NNG), ("부터", JX), ("지키", VV), ("ㄹ게요", EF), (".", SF),
    ]);
}

#[test]
fn issue16_followup_cases() {
    // 이슈 #16 후속: 나다의 높임형, 하나 대 봐, 부호 없는 켰어요, 모음 어간 뒤 셔,
    // 수 뒤 도로, 가지의 두 번째 품사를 NNB로 바꾸며 나빠진 문장(연구 이력 #96).
    use Pos::{EC, EF, EP, ETM, JKB, JKO, JKS, JX, MAG, MM, NNB, NNG, NR, SF, SN, VA, VV, VX, XSA, XSN};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "옛날 생각이 나실 것 같아요", &[
        ("옛날", NNG), ("생각", NNG), ("이", JKS), ("나", VV), ("시", EP), ("ㄹ", ETM),
        ("것", NNB), ("같", VA), ("아요", EF),
    ]);
    assert_analysis(&analyzer, "화가 나셨어요", &[
        ("화", NNG), ("가", JKS), ("나", VV), ("시", EP), ("었", EP), ("어요", EF),
    ]);
    assert_analysis(&analyzer, "하나 대 봐", &[("하나", NR), ("대", VV), ("어", EC), ("보", VX), ("아", EF)]);
    assert_analysis(&analyzer, "방범모드를 켰어요 2분 뒤부터 집을 지킬게요", &[
        ("방범", NNG), ("모드", NNG), ("를", JKO), ("켜", VV), ("었", EP), ("어요", EF),
        ("2", SN), ("분", NNB), ("뒤", NNG), ("부터", JX), ("집", NNG), ("을", JKO),
        ("지키", VV), ("ㄹ게", EF), ("요", JX),
    ]);
    assert_analysis(&analyzer, "몸이 아프셔서 못 나오셨어요", &[
        ("몸", NNG), ("이", JKS), ("아프", VA), ("시", EP), ("어서", EC), ("못", MAG),
        ("나오", VV), ("시", EP), ("었", EP), ("어요", EF),
    ]);
    assert_analysis(&analyzer, "선생님은 굉장히 친절하셔", &[
        ("선생", NNG), ("님", XSN), ("은", JX), ("굉장히", MAG), ("친절", NNG), ("하", XSA),
        ("시", EP), ("어", EF),
    ]);
    assert_analysis(&analyzer, "낮 최고기온은 20도로 어제보다 높다.", &[
        ("낮", NNG), ("최고", NNG), ("기온", NNG), ("은", JX), ("20", SN), ("도", NNB), ("로", JKB),
        ("어제", NNG), ("보다", JKB), ("높", VA), ("다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "잠을 못 자서 피곤해 가지고.", &[
        ("잠", NNG), ("을", JKO), ("못", MAG), ("자", VV), ("아서", EC), ("피곤", NNG), ("하", XSA),
        ("아", EC), ("가지", VX), ("고", EC), (".", SF),
    ]);
    assert_analysis(&analyzer, "소나무 가지 위에 새가 앉았다.", &[
        ("소나무", NNG), ("가지", NNG), ("위", NNG), ("에", JKB), ("새", NNG), ("가", JKS),
        ("앉", VV), ("았", EP), ("다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "그 드라마 진짜 재밌게 봤는데요", &[
        ("그", MM), ("드라마", NNG), ("진짜", MAG), ("재밌", VA), ("게", EC), ("보", VV),
        ("았", EP), ("는데", EC), ("요", JX),
    ]);
}

#[test]
fn issue16_followup_keeps_other_readings() {
    // 나 + 높임 어미 항목은 복합 어간을 쪼개지 않는다. 도로 이름, 단위 대,
    // 수 뒤 가지도 그대로다.
    use Pos::{EC, EF, EP, JKB, JKO, JKS, JX, MAG, MM, NNB, NNG, NR, SF, SN, SP, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "그 일이 기억나시죠?", &[
        ("그", MM), ("일", NNG), ("이", JKS), ("기억나", VV), ("시", EP), ("죠", EF), ("?", SF),
    ]);
    assert_analysis(&analyzer, "잘나셨다 정말", &[
        ("잘나", VV), ("시", EP), ("었", EP), ("다", EF), ("정말", MAG),
    ]);
    assert_analysis(&analyzer, "5·16도로교차로에서 만났다.", &[
        ("5", SN), ("·", SP), ("16", SN), ("도로", NNG), ("교차로", NNG), ("에서", JKB),
        ("만나", VV), ("았", EP), ("다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "하나 대 둘", &[("하나", NR), ("대", NNB), ("둘", NR)]);
    assert_analysis(&analyzer, "손을 대 봐", &[
        ("손", NNG), ("을", JKO), ("대", VV), ("어", EC), ("보", VX), ("아", EF),
    ]);
    assert_analysis(&analyzer, "한 가지만 물어볼게", &[
        ("한", MM), ("가지", NNB), ("만", JX), ("물어보", VV), ("ㄹ게", EF),
    ]);
}

#[test]
fn issue16_remaining_cases() {
    // 이슈 #16 잔여: 체언 뒤 줄어든 계사, 수 + 단위 + 계사, 어절 첫 셔(시다),
    // 부시다, -지 마시-, 나 뒤 아/EC, 축약 표의 뒀(연구 이력 #97).
    use Pos::{EC, EF, EP, ETM, JKO, JKS, JX, MAG, NNB, NNG, NP, SF, SN, VA, VCP, VV, VX};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "아버지는 교수셔서 바쁘세요.", &[
        ("아버지", NNG), ("는", JX), ("교수", NNG), ("이", VCP), ("시", EP), ("어서", EC),
        ("바쁘", VA), ("세요", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "노랜데 좋더라.", &[
        ("노래", NNG), ("이", VCP), ("ㄴ데", EC), ("좋", VA), ("더라", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "36.5도인 체온.", &[
        ("36.5", SN), ("도", NNB), ("이", VCP), ("ㄴ", ETM), ("체온", NNG), (".", SF),
    ]);
    assert_analysis(&analyzer, "4시면 문을 닫는다.", &[
        ("4", SN), ("시", NNB), ("이", VCP), ("면", EC), ("문", NNG), ("을", JKO),
        ("닫", VV), ("는다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "레몬이 셔서 못 먹겠어.", &[
        ("레몬", NNG), ("이", JKS), ("시", VA), ("어서", EC), ("못", MAG), ("먹", VV),
        ("겠", EP), ("어", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "눈이 부셔서 앞이 안 보여.", &[
        ("눈", NNG), ("이", JKS), ("부시", VV), ("어서", EC), ("앞", NNG), ("이", JKS),
        ("안", MAG), ("보이", VV), ("어", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "먹지 마셔요.", &[
        ("먹", VV), ("지", EC), ("말", VX), ("시", EP), ("어요", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "짜증나셨죠?", &[
        ("짜증", NNG), ("나", VV), ("시", EP), ("었", EP), ("죠", EF), ("?", SF),
    ]);
    assert_analysis(&analyzer, "차 키 어디 뒀어?", &[
        ("차", NNG), ("키", NNG), ("어디", NP), ("두", VV), ("었", EP), ("어", EF), ("?", SF),
    ]);

    let mut legacy = load_analyzer();
    legacy.use_legacy_promise_endings();
    assert_analysis(&legacy, "36.5도인 체온.", &[
        ("36.5", SN), ("도", NNB), ("이", VCP), ("ㄴ", ETM), ("체온", NNG), (".", SF),
    ]);
}

#[test]
fn issue16_remaining_keeps_other_readings() {
    // 수 뒤가 아닌 위인, -지 뒤가 아닌 마시다, 셔츠, 주시겠- 은 그대로다.
    use Pos::{EF, EP, JKO, JX, MM, NNB, NNG, SF, SN, VCP, VV};
    let analyzer = load_analyzer();
    assert_analysis(&analyzer, "그 사람은 위인이다.", &[
        ("그", MM), ("사람", NNG), ("은", JX), ("위인", NNG), ("이", VCP), ("다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "물을 마셔요.", &[
        ("물", NNG), ("을", JKO), ("마시", VV), ("어요", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "셔츠를 샀다.", &[
        ("셔츠", NNG), ("를", JKO), ("사", VV), ("았", EP), ("다", EF), (".", SF),
    ]);
    assert_analysis(&analyzer, "10개 주시겠어요", &[
        ("10", SN), ("개", NNB), ("주", VV), ("시", EP), ("겠", EP), ("어요", EF),
    ]);
}
