.PHONY: build up test lint shell

build:
\tdocker build -t rag-app:latest .

up:
\tdocker-compose up --build

test:
\tpytest -q

lint:	
\tpylint --rcfile=.pylintrc production_rag_flask_app_integrated.py legal_rag_helpers.py

shell:
\tdocker run --rm -it -v $$(pwd):/app -w /app rag-app:latest /bin/bash
