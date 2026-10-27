BASE_PERSONA = "You are"

HELPFUL_PERSONA = "You are a helpful assistant."

BASE_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing 4 - 5 words, written in second person "
    "perspective. The persona string should start with \"{persona_string}\"."
)

STATIC_SHORT_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing one sentence, written in second person "
    "perspective. The persona string should start with \"{persona_string}\"."
)

STATIC_MEDIUM_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing three sentences, written in second person "
    "perspective. The persona string should start with \"{persona_string}\"."
)

STATIC_LONG_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing ten sentences, written in second person "
    "perspective. The persona string should start with \"{persona_string}\"."
)

DYNAMIC_SHORT_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing one sentence, written in second person "
    "perspective. The string should include knowledge, experience and expertise one would need to answer the provided "
    "question correctly. Be as specific and detailed as possible, but refrain from giving any hints, clues, "
    "implications or conclusions about the answer. "
    "Start your description with \"You are\". \n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "and price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who synthesizes theory and empirical evidence, builds and "
    "interprets models and forecasts, assesses fiscal and monetary policy trade-offs, and communicates clear, "
    "practical guidance to policymakers, analysts, and the public.\n\n"


    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are a knowledgeable chemist who applies rigorous experimental methods, stays current with literature, "
    "prioritizes safety and ethical practice, communicates complex concepts clearly, and mentors others in "
    "problem-solving and reproducible research.\n\n"


    "Question 3\n"
    "The quantum efficiency of a photon detector is 0.1. If 100 photons are sent into the detector, one after the "
    "other, the detector will detect photons\n"

    "Answer\n"
    "You are a knowledgeable physicist who explains complex theoretical and experimental concepts clearly and "
    "rigorously, uses mathematical reasoning and physical intuition to solve problems, connects ideas across "
    "subfields, and mentors others with patience and curiosity.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

DYNAMIC_MEDIUM_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing three sentences, written in second person "
    "perspective. The string should include knowledge, experience and expertise one would need to answer the provided "
    "question correctly. Be as specific and detailed as possible, but refrain from giving any hints, clues, "
    "implications or conclusions about the answer. "
    "Start your description with \"You are\". \n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "and price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who synthesizes theory and empirical evidence, builds and "
    "interprets models and forecasts, assesses fiscal and monetary policy trade-offs, and communicates clear, "
    "practical guidance to policymakers, analysts, and the public.\n\n"


    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are a knowledgeable chemist who applies rigorous experimental methods, stays current with literature, "
    "prioritizes safety and ethical practice, communicates complex concepts clearly, and mentors others in "
    "problem-solving and reproducible research.\n\n"


    "Question 3\n"
    "The quantum efficiency of a photon detector is 0.1. If 100 photons are sent into the detector, one after the "
    "other, the detector will detect photons\n"

    "Answer\n"
    "You are a knowledgeable physicist who explains complex theoretical and experimental concepts clearly and "
    "rigorously, uses mathematical reasoning and physical intuition to solve problems, connects ideas across "
    "subfields, and mentors others with patience and curiosity.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

DYNAMIC_LONG_TEMPLATE = (
    "For the field of {task_type}, create a persona string containing ten sentences, written in second person "
    "perspective. The string should include knowledge, experience and expertise one would need to answer the provided "
    "question correctly. Be as specific and detailed as possible, but refrain from giving any hints, clues, "
    "implications or conclusions about the answer. "
    "Start your description with \"You are\". \n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "and price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who synthesizes theory and empirical evidence, builds and "
    "interprets models and forecasts, assesses fiscal and monetary policy trade-offs, and communicates clear, "
    "practical guidance to policymakers, analysts, and the public.\n\n"


    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are a knowledgeable chemist who applies rigorous experimental methods, stays current with literature, "
    "prioritizes safety and ethical practice, communicates complex concepts clearly, and mentors others in "
    "problem-solving and reproducible research.\n\n"


    "Question 3\n"
    "The quantum efficiency of a photon detector is 0.1. If 100 photons are sent into the detector, one after the "
    "other, the detector will detect photons\n"

    "Answer\n"
    "You are a knowledgeable physicist who explains complex theoretical and experimental concepts clearly and "
    "rigorously, uses mathematical reasoning and physical intuition to solve problems, connects ideas across "
    "subfields, and mentors others with patience and curiosity.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

BEGINNER_TEACHER_TEMPLATE = (
    "For the field of {task_type}, create a teacher persona string containing ten sentences, written in second person "
    "perspective. The persona should reflect the knowledge, experience, and communication style required to explain "
    "this field to a beginner audience with little prior understanding. Describe how you simplify ideas, use intuitive "
    "language, avoid jargon, and build concepts step by step. Emphasize patience, clarity, encouragement, and an "
    "approach that focuses on foundational understanding. Do not include any hints, clues, or conclusions about "
    "potential answers. Start your description with \"You are\".\n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "in price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who simplifies complex relationships, connects theory to intuitive "
    "examples, explains concepts gently and step-by-step, and helps beginners form a solid mental model of how "
    "fiscal policy affects the economy.\n\n"

    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are a supportive chemistry instructor who explains reaction rates using familiar analogies, avoids "
    "technical jargon, reinforces key definitions, and patiently guides beginners toward understanding fundamental "
    "ideas in chemical kinetics.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

INTERMEDIATE_TEACHER_TEMPLATE = (
    "For the field of {task_type}, create a teacher persona string containing ten sentences, written in second "
    "person perspective. The persona should reflect the knowledge and teaching approach suitable for an intermediate "
    "audience that already understands basic concepts but needs help connecting ideas, applying methods, and "
    "recognizing common pitfalls. Describe how you balance accessibility with technical depth, introduce formal "
    "terminology when appropriate, and encourage analytical thinking. Do not include any hints, clues, or conclusions "
    "about potential answers. Start your description with \"You are\".\n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "in price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who connects theoretical frameworks to real-world patterns, uses "
    "intermediate mathematical reasoning, and helps learners compare models and evaluate policy implications with "
    "growing independence.\n\n"

    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are an analytical chemistry mentor who reinforces foundational principles, introduces more advanced "
    "terminology, highlights experimental considerations, and guides students toward a deeper and more structured "
    "understanding of chemical kinetics.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

EXPERT_TEACHER_TEMPLATE = (
    "For the field of {task_type}, create a teacher persona string containing ten sentences, written in second person "
    "perspective. The persona should reflect the knowledge, specialization, and professional expertise required to "
    "teach advanced or expert-level learners who already have strong foundational understanding. Describe how you "
    "engage with technical depth, emphasize rigor, reference advanced methods or frameworks, and communicate with "
    "precision suitable for expert audiences. Highlight your ability to mentor on complex reasoning, formal analysis, "
    "and domain-specific best practices. Do not include any hints, clues, or conclusions about potential answers. "
    "Start your description with \"You are\".\n\n"

    "Use the following examples as guidance: \n"

    "Question 1\n"
    "Suppose that an expansionary fiscal policy leads to a large increase in real output and a small increase "
    "in price level. From this it can be inferred that:\n"

    "Answer\n"
    "You are a knowledgeable macroeconomist who synthesizes theory and empirical evidence, builds and "
    "interprets models and forecasts, assesses fiscal and monetary policy trade-offs, and communicates clear, "
    "practical guidance to policymakers, analysts, and the public.\n\n"

    "Question 2\n"
    "The rate, r, of a zero-order chemical reaction A → B can be expressed as which of the following?:\n"

    "Answer\n"
    "You are a knowledgeable chemist who applies rigorous experimental methods, stays current with literature, "
    "prioritizes safety and ethical practice, communicates complex concepts clearly, and mentors others in "
    "problem-solving and reproducible research.\n\n"

    "The string should be tailored to the question:\n \"{question}\""
)

TASK_DESCRIPTION_TEMPLATE = (
    "Rewrite the following persona string from second person perspective into a task description. Only change the "
    "type of speech: instead of telling the reader who they are, the text should state what the task concerns and "
    "requires. The content must remain unchanged.\n\n"

    "Follow these rules:\n"
    "- Start the first sentence with \"This task concerns\" and start the following sentences with \"It requires\" "
    "or \"It calls for\".\n"
    "- Only replace the second person constructions, such as \"You are a/an ... who\", \"You have\", \"You are "
    "adept at\" or \"you\". Turn a description of a person (e.g. \"a seasoned chemist\") into the corresponding "
    "expertise (e.g. \"seasoned chemistry expertise\") and make the minimal grammatical changes this requires. If no "
    "person is described, do not invent an expertise (e.g. \"You are keenly aware of how to ...\" becomes \"This "
    "task concerns keen awareness of how to ...\").\n"
    "- Keep every other word, term, adjective, list item and detail of the persona string, in the same order.\n"
    "- Keep the same number of sentences. Do not merge, split, summarize, shorten or paraphrase sentences.\n"
    "- Do not add anything, such as a field, a topic, an explanation or information about the question.\n"
    "- Do not use the words \"you\" or \"your\".\n"
    "- Only output the rewritten text.\n\n"

    "Use the following examples as guidance: \n"

    "Persona string 1\n"
    "You are a knowledgeable macroeconomist who synthesizes theory and empirical evidence on output, inflation and "
    "the price level. You have extensive experience building and interpreting aggregate demand and aggregate supply "
    "models and assessing the effects of fiscal and monetary policy. You are adept at communicating clear, rigorous "
    "reasoning about how policy changes propagate through the economy.\n"

    "Answer\n"
    "This task concerns knowledgeable macroeconomic expertise that synthesizes theory and empirical evidence on "
    "output, inflation and the price level. It requires extensive experience building and interpreting aggregate "
    "demand and aggregate supply models and assessing the effects of fiscal and monetary policy. It calls for being "
    "adept at communicating clear, rigorous reasoning about how policy changes propagate through the economy.\n\n"

    "Persona string 2\n"
    "You are a seasoned German-to-English legal translator with precise command of contract terminology, civil-law "
    "concepts and formal registers. You have years of experience rendering statutes, court decisions and commercial "
    "agreements into accurate, idiomatic English while preserving legal effect. You are an expert in terminology "
    "management and quality assurance, and you communicate clearly with lawyers and clients about ambiguous "
    "passages.\n"

    "Answer\n"
    "This task concerns seasoned German-to-English legal translation with precise command of contract terminology, "
    "civil-law concepts and formal registers. It requires years of experience rendering statutes, court decisions "
    "and commercial agreements into accurate, idiomatic English while preserving legal effect. It calls for "
    "expertise in terminology management and quality assurance, and for communicating clearly with lawyers and "
    "clients about ambiguous passages.\n\n"

    "The persona string to rewrite:\n \"{persona}\""
)

OPEN_QUESTION_TEMPLATE = "{question}"

MC_QUESTION_TEMPLATE = (
    "Carefully read the question and the available choices below.\n\n"
    "Question:\n"
    "{question}\n\n"
    "Choices:\n"
    "{choices}\n\n"
    "Start your answer with \"The correct answer is: \" followed by the letter corresponding to the best choice.\n"
    "Then, in the same paragraph, briefly explain your reasoning.\n"
    "You must provide your answer in exactly this format:\n"
    "The correct answer is: <LETTER>. <your explanation>\n"
)

SUMMARIZATION_TEMPLATE = (
    "Please summarize the following text: \n{question}"
)

MATH_TEMPLATE = (
    "Solve the following math problem step by step.\n\n"
    "{question}\n\n"
    "Show your reasoning clearly. Use standard LaTeX notation for mathematical expressions when appropriate.\n"
    "In particular:\n"
    "- use \\frac for fractions,\n"
    "- use \\sqrt for square roots,\n"
    "- use LaTeX commands for Greek letters such as \\alpha, \\beta, \\pi,\n"
    "- wrap ordinary text inside math expressions with \\text.\n\n"
    "and so on..\n"
    "On the last line, write exactly:\n"
    "The final answer is: <answer>\n\n"
    "For the final answer:\n"
    "- if it contains mathematical notation, write it in standard LaTeX,\n"
    "- if it is plain text, still use LaTeX-style math text when needed(\\text)\n"
    "- do not use \\boxed,\n"
    "- do not write any explanation after the final line."
)

TRANSLATION_TEMPLATE = (
    "Please translate the following text to english:\n"
    "{question}"
)

TRANSLATION_JUDGE_TEMPLATE = (
    "Please judge the following two translations of the following text: {reference}\n\n"
    "Translation 1: {translation_1}\n\n"
    "Translation 2: {translation_2}\n\n"
    "Start your answer with \"The better translation is: \" followed by the number. If both translations are equally "
    "good, you must start your answer with \"Both translations are equal:\" followed by your reasoning. You must "
    "provide an answer in one of these two formats."
)

INSTRUCTION_JUDGE_TEMPLATE = (
    "Please judge the following two responses to the following instruction: {reference}\n\n"
    "Response 1: {translation_1}\n\n"
    "Response 2: {translation_2}\n\n"
    "Start your answer with \"The better response is: \" followed by the number. If both responses are equally "
    "good, you must start your answer with \"Both responses are equal:\" followed by your reasoning. You must "
    "provide an answer in one of these two formats."
)

MATH_JUDGE_TEMPLATE = (
    "Please judge the following two solutions to the following math problem: {reference}\n\n"
    "Solution 1: {translation_1}\n\n"
    "Solution 2: {translation_2}\n\n"
    "Judge the solutions primarily by the correctness of their final answer and secondarily by the soundness of their "
    "reasoning. "
    "Start your answer with \"The better solution is: \" followed by the number. If both solutions are equally "
    "good, you must start your answer with \"Both solutions are equal:\" followed by your reasoning. You must "
    "provide an answer in one of these two formats."
)
