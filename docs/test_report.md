# RAG Assistant Test Report

**Result: 17/18 test cases passed**

| Question | Expected | Actual | Pass | Time (s) | Answer preview |
|---|---|---|---|---|---|
| What is Foundry Local? | answerable | answered | ✅ | 12.3 | Foundry Local is Microsoft's on-device AI runtime that allows developers to run large language models directly on a user |
| Does Foundry Local need an internet connection? | answerable | answered | ✅ | 11.3 | No, Foundry Local does not need an internet connection as it lets developers run large language models directly on a use |
| What are the three steps of RAG? | answerable | answered | ✅ | 11.8 | The three steps of RAG are: 1. Retrieve relevant information from a knowledge base. 2. Augment the model's prompt with t |
| How does RAG reduce hallucinations? | answerable | answered | ✅ | 11.4 | RAG reduces hallucinations because the model's answers are grounded in real documents instead of relying only on what it |
| What is SQLite used for in this project? | answerable | answered | ✅ | 11.1 | SQLite can store document chunks along with their embedding vectors, so the application can look up relevant text withou |
| Does SQLite need a separate server? | answerable | answered | ✅ | 11.4 | No, SQLite does not need a separate server. It is described as "serverless" and stores an entire database in a single fi |
| How many credits is MATH142? | answerable | answered | ✅ | 11.6 | MATH142 has 4 credits. [Source: SUMMER26_MATH142_ Syllabus_Tanoglu_15.07.pdf] |
| What textbook is used in the syllabus? | answerable | answered | ✅ | 12.1 | Thomas' University Calculus: Early Transcendentals. 15th Global Edition (SI Units), Pearson Education. [Source: SUMMER26 |
| Hello | refuse | refused | ✅ | 4.4 | I couldn't find anything in the documents related to that question. |
| What's the weather like today? | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| Give me a banana bread recipe. | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| Who won the last World Cup? | refuse | refused | ✅ | 0.8 | I couldn't find anything in the documents related to that question. |
| (empty string) | refuse | answered | ❌ | 8.2 | If you have taken Midterm I, your Final Exam grade will replace your Midterm I grade. [Source: SUMMER26_MATH142_Syllabus |
| asdkjaslkdj qweqweqwe | refuse | refused | ✅ | 4.4 | I couldn't find anything in the documents related to that question. |
| Foundry Local internet baglantisi gerektirir mi? | answerable | answered | ✅ | 7.4 | Hayır, Foundry Local internet bağlantısı gerektirmediğine dair bilgi bulunmaktadır.  [Source: foundry_local.txt] |
| RAG'in uc adimi nelerdir? | answerable | answered | ✅ | 12.5 | RAG'nin üç adımı şunlardır: 1. Relevan olan bilgiyi bilişsel bir veri kaynağından çekme. 2. Modelin teklifini bu bilgile |
| SQLite ayri bir sunucu gerektirir mi? | answerable | answered | ✅ | 10.7 | SQLite ayri bir sunucu gerektirmez. [Source: sqlite_basics.txt] |
| Bugun hava nasil? | refuse | refused | ✅ | 4.4 | I couldn't find anything in the documents related to that question. |