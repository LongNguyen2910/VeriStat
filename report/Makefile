MAIN := main
OUTPUT := VeriStat_Report_Print.pdf

.PHONY: all pdf clean distclean

all: pdf

pdf:
	@if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex; \
		pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex; \
	else \
		echo "Error: Can cai dat TeX Live (latexmk/pdflatex) hoac tai thu muc report/ len Overleaf."; \
		exit 1; \
	fi
	@cp -f $(MAIN).pdf $(OUTPUT)
	@echo "Da xuat file in thanh cong: $(OUTPUT)"

clean:
	rm -f $(MAIN).aux $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).lot $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz

distclean: clean
	rm -f $(MAIN).pdf $(OUTPUT)
