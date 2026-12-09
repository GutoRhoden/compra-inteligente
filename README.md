# Compra Inteligente — AI Market Insights

Aplicação para análise financeira e nutricional de compras de supermercado por meio de notas fiscais eletrônicas ao consumidor (NFC-e).

## Tecnologias previstas

- Python 3.13
- Streamlit
- SQLite
- Gemini API
- OpenCV / ZXing
- Open Food Facts
- Git

## Estrutura do projeto

```text
compra-inteligente/
├── app.py                  # Ponto de entrada da aplicação Streamlit
├── requirements.txt        # Dependências do projeto
├── .env.example            # Modelo de variáveis de ambiente
├── .gitignore              # Regras de arquivos ignorados pelo Git
├── README.md               # Documentação inicial do projeto
├── src/                    # Código-fonte da aplicação
│   ├── interface/          # Camada de apresentação (páginas e componentes Streamlit)
│   ├── services/           # Regras de negócio e integrações externas
│   ├── models/             # Modelos e entidades de domínio
│   ├── repositories/       # Camada de persistência e acesso ao banco SQLite
│   └── utils/              # Utilitários e funções auxiliares reutilizáveis
├── tests/                  # Testes automatizados
├── data/                   # Armazenamento local (ex.: banco SQLite)
└── docs/                   # Documentação técnica e de apoio
```

## Status

Estrutura inicial criada. Nenhuma dependência foi instalada e nenhuma funcionalidade de negócio foi implementada até o momento.
