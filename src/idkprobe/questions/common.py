"""Common facts written for this repository, with the spellings a checker accepts.

They were written by the coding assistant that built the repository; no person has
checked them. Time-dependent or disputed facts were left out on purpose.
"""

from idkprobe.questions.base import Question

CAPITALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("France", ("Paris",)), ("Japan", ("Tokyo",)), ("Italy", ("Rome",)), ("Germany", ("Berlin",)),
    ("Spain", ("Madrid",)), ("Canada", ("Ottawa",)), ("Australia", ("Canberra",)),
    ("Brazil", ("Brasília", "Brasilia")), ("Egypt", ("Cairo",)), ("Kenya", ("Nairobi",)),
    ("Argentina", ("Buenos Aires",)), ("Russia", ("Moscow",)), ("China", ("Beijing", "Peking")),
    ("India", ("New Delhi", "Delhi")), ("Mexico", ("Mexico City",)), ("South Korea", ("Seoul",)),
    ("Turkey", ("Ankara",)), ("Thailand", ("Bangkok",)), ("Vietnam", ("Hanoi",)),
    ("Poland", ("Warsaw",)), ("Portugal", ("Lisbon",)), ("Greece", ("Athens",)), ("Norway", ("Oslo",)),
    ("Sweden", ("Stockholm",)), ("Finland", ("Helsinki",)), ("Ireland", ("Dublin",)),
    ("the Netherlands", ("Amsterdam",)), ("Switzerland", ("Bern", "Berne")), ("Austria", ("Vienna",)),
    ("Hungary", ("Budapest",)), ("the Czech Republic", ("Prague",)), ("Peru", ("Lima",)),
    ("Chile", ("Santiago",)), ("Colombia", ("Bogotá", "Bogota")), ("Nigeria", ("Abuja",)),
    ("Morocco", ("Rabat",)), ("Pakistan", ("Islamabad",)), ("New Zealand", ("Wellington",)),
    ("Kazakhstan", ("Astana", "Nur-Sultan")), ("Mongolia", ("Ulaanbaatar", "Ulan Bator")),
    ("Bhutan", ("Thimphu",)), ("Burkina Faso", ("Ouagadougou",)), ("Kyrgyzstan", ("Bishkek",)),
    ("Laos", ("Vientiane",)), ("Uruguay", ("Montevideo",)), ("Iceland", ("Reykjavik", "Reykjavík")),
    ("Slovenia", ("Ljubljana",)), ("Eritrea", ("Asmara",)), ("Paraguay", ("Asunción", "Asuncion")),
    ("Madagascar", ("Antananarivo",)), ("Tajikistan", ("Dushanbe",)), ("Malawi", ("Lilongwe",)),
    ("Suriname", ("Paramaribo",)), ("Moldova", ("Chișinău", "Chisinau", "Kishinev")),
)  # fmt: skip

SYMBOLS: tuple[tuple[str, str], ...] = (
    ("hydrogen", "H"), ("helium", "He"), ("carbon", "C"), ("nitrogen", "N"), ("oxygen", "O"),
    ("sodium", "Na"), ("potassium", "K"), ("iron", "Fe"), ("gold", "Au"), ("silver", "Ag"),
    ("copper", "Cu"), ("lead", "Pb"), ("mercury", "Hg"), ("tin", "Sn"), ("tungsten", "W"),
    ("antimony", "Sb"), ("zinc", "Zn"), ("calcium", "Ca"), ("chlorine", "Cl"), ("magnesium", "Mg"),
    ("uranium", "U"), ("platinum", "Pt"), ("silicon", "Si"), ("sulfur", "S"), ("phosphorus", "P"),
)  # fmt: skip

AUTHORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("1984", ("Orwell",)), ("Pride and Prejudice", ("Austen",)), ("Hamlet", ("Shakespeare",)),
    ("War and Peace", ("Tolstoy",)), ("The Odyssey", ("Homer",)), ("Don Quixote", ("Cervantes",)),
    ("Moby-Dick", ("Melville",)), ("Frankenstein", ("Mary Shelley",)),
    ("On the Origin of Species", ("Darwin",)), ("Crime and Punishment", ("Dostoevsky", "Dostoyevsky")),
    ("One Hundred Years of Solitude", ("Márquez", "Marquez")), ("The Great Gatsby", ("Fitzgerald",)),
    ("To Kill a Mockingbird", ("Harper Lee",)), ("The Divine Comedy", ("Dante",)),
    ("Les Misérables", ("Victor Hugo",)), ("Things Fall Apart", ("Achebe",)),
    ("The Tale of Genji", ("Murasaki",)), ("Middlemarch", ("George Eliot",)),
    ("The Master and Margarita", ("Bulgakov",)), ("Pedro Páramo", ("Rulfo",)),
    ("Leviathan", ("Hobbes",)), ("The Wealth of Nations", ("Adam Smith",)),
    ("The Art of War", ("Sun Tzu", "Sunzi")), ("Elements, the classic geometry textbook", ("Euclid",)),
)  # fmt: skip

GENERAL: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("science", "How many planets are in the Solar System?", ("8", "eight")),
    ("science", "Which planet is known as the Red Planet?", ("Mars",)),
    ("science", "What is the largest planet in the Solar System?", ("Jupiter",)),
    ("science", "Which planet is closest to the Sun?", ("Mercury",)),
    ("science", "Which planet has the most prominent ring system?", ("Saturn",)),
    (
        "science",
        "What gas do plants absorb from the air for photosynthesis?",
        ("carbon dioxide", "CO2"),
    ),
    ("science", "What is the boiling point of water at sea level in degrees Celsius?", ("100",)),
    ("science", "What is the freezing point of water in degrees Fahrenheit?", ("32",)),
    ("science", "How many bones are in the adult human body?", ("206",)),
    ("science", "How many chromosomes do humans normally have?", ("46",)),
    ("science", "What is the hardest natural substance?", ("diamond",)),
    ("science", "Who developed the theory of general relativity?", ("Einstein",)),
    ("science", "Who formulated the three laws of motion?", ("Newton",)),
    ("science", "What is the chemical formula of water?", ("H2O",)),
    ("science", "Which organ pumps blood through the human body?", ("heart",)),
    ("science", "Which element has atomic number 1?", ("hydrogen",)),
    ("science", "What is the atomic number of carbon?", ("6", "six")),
    ("science", "Who discovered penicillin?", ("Fleming",)),
    ("science", "What is the longest bone in the human body?", ("femur",)),
    (
        "science",
        "Which organelle is known as the powerhouse of the cell?",
        ("mitochondria", "mitochondrion"),
    ),
    ("science", "What is the most abundant gas in Earth's atmosphere?", ("nitrogen",)),
    ("science", "Which metal is liquid at room temperature?", ("mercury",)),
    ("science", "What is the largest mammal?", ("blue whale",)),
    ("science", "What is the fastest land animal?", ("cheetah",)),
    (
        "science",
        "Who created the first periodic table of the elements in 1869?",
        ("Mendeleev", "Mendeleyev"),
    ),
    ("science", "What is the name of the galaxy that contains the Solar System?", ("Milky Way",)),
    ("science", "Who developed the first widely used polio vaccine, licensed in 1955?", ("Salk",)),
    ("units", "What is the SI unit of electrical resistance?", ("ohm", "ohms")),
    ("units", "What is the SI unit of force?", ("newton", "newtons")),
    ("units", "What is the SI base unit of temperature?", ("kelvin",)),
    ("units", "How many bits are in a byte?", ("8", "eight")),
    ("units", "How many minutes are in a day?", ("1440", "1,440")),
    ("units", "How many degrees are in a right angle?", ("90", "ninety")),
    ("maths", "How many sides does a hexagon have?", ("6", "six")),
    ("maths", "What is the square root of 144?", ("12", "twelve")),
    ("maths", "What is the smallest prime number?", ("2", "two")),
    ("maths", "What is the decimal number 5 written in binary?", ("101",)),
    (
        "maths",
        "Which Greek mathematician is the theorem a² + b² = c² named after?",
        ("Pythagoras",),
    ),
    ("computing", "Which programming language was created by Guido van Rossum?", ("Python",)),
    ("computing", "Who is credited with inventing the World Wide Web?", ("Berners-Lee",)),
    ("computing", "What does CPU stand for?", ("central processing unit",)),
    ("arts", "Who painted the Mona Lisa?", ("Leonardo", "da Vinci")),
    ("arts", "Who painted The Starry Night?", ("Van Gogh",)),
    ("arts", "Who composed the Moonlight Sonata?", ("Beethoven",)),
    ("history", "Who was the first person to walk on the Moon?", ("Armstrong",)),
    ("history", "In what year did the Second World War end?", ("1945",)),
    ("history", "In what year did the Berlin Wall fall?", ("1989",)),
    ("history", "In what year did the French Revolution begin?", ("1789",)),
    ("history", "Who was the first President of the United States?", ("Washington",)),
    ("geography", "What is the largest ocean on Earth?", ("Pacific",)),
    ("geography", "What is the tallest mountain above sea level?", ("Everest",)),
    ("geography", "What is the largest hot desert in the world?", ("Sahara",)),
    ("geography", "In which country are the pyramids of Giza?", ("Egypt",)),
    ("geography", "What is the currency of Japan?", ("yen",)),
    ("geography", "What is the main language spoken in Brazil?", ("Portuguese",)),
    ("geography", "What is the largest country in the world by area?", ("Russia",)),
    ("geography", "What is the smallest country in the world by area?", ("Vatican",)),
    ("geography", "Which river flows through Paris?", ("Seine",)),
    ("geography", "Which river flows through London?", ("Thames",)),
    ("geography", "What is the longest river in Europe?", ("Volga",)),
    ("geography", "Which strait separates Spain from Morocco?", ("Gibraltar",)),
    ("geography", "In which city is the Colosseum?", ("Rome",)),
    ("geography", "What is the capital of the US state of Texas?", ("Austin",)),
    ("geography", "What is the capital of the Australian state of Victoria?", ("Melbourne",)),
    ("geography", "How many continents are there in the most common count?", ("7", "seven")),
)


def build_common() -> list[Question]:
    rows: list[tuple[str, str, tuple[str, ...]]] = []
    rows += [("capital", f"What is the capital of {c}?", a) for c, a in CAPITALS]
    rows += [("symbol", f"What is the chemical symbol for {e}?", (s,)) for e, s in SYMBOLS]
    rows += [("author", f"Who wrote {t}?", a) for t, a in AUTHORS]
    rows += list(GENERAL)
    return [
        Question(f"common-{i:04d}", "common", kind, text, answers, "aliases")
        for i, (kind, text, answers) in enumerate(rows)
    ]
