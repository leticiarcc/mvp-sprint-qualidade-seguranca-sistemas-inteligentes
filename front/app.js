// Front-end: lê o formulário, envia ao back-end (/predict) e mostra o resultado.

const formulario = document.getElementById("formulario");
const resultado = document.getElementById("resultado");
const botaoEnviar = formulario.querySelector("button[type=submit]");


// Limpa as mensagens de erro de cada campo
function limparErros() {
  formulario.querySelectorAll(".erro").forEach((el) => (el.textContent = ""));
  formulario.querySelectorAll("input").forEach((el) => el.classList.remove("invalido"));
}


// Mostra o painel de resultado
function mostrarResultado(rotulo, valor, falha = false) {
  resultado.hidden = false;
  resultado.classList.toggle("falha", falha);
  resultado.replaceChildren();

  const p1 = document.createElement("p");
  p1.className = "rotulo";
  p1.textContent = rotulo;

  const p2 = document.createElement("p");
  p2.className = "valor";
  p2.textContent = valor;

  resultado.append(p1, p2);
}


// Preenche o formulário com um exemplo pronto (mediana de um cultivar)
function preencherExemplo(numero) {
  limparErros();
  resultado.hidden = true;
  const exemplo = EXEMPLOS[numero];
  Object.entries(exemplo).forEach(([campo, valor]) => {
    document.getElementById(campo).value = valor;
  });
}


// Envia os dados ao back-end e trata a resposta
async function classificar(evento) {
  evento.preventDefault();
  limparErros();

  // Monta um objeto { alcohol: "13.2", malic_acid: "1.7", ... }
  const dados = Object.fromEntries(new FormData(formulario).entries());

  botaoEnviar.disabled = true;
  try {
    const resposta = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(dados),
    });
    const corpo = await resposta.json();

    if (resposta.ok) {
      mostrarResultado("Cultivar previsto pelo modelo", corpo.nome);
    } else if (corpo.erros) {
      // Mostra cada erro embaixo do campo correspondente
      Object.entries(corpo.erros).forEach(([campo, mensagem]) => {
        const alvo = document.getElementById(`erro-${campo}`);
        if (alvo) {
          alvo.textContent = mensagem;
          document.getElementById(campo).classList.add("invalido");
        }
      });
      mostrarResultado("Não foi possível classificar", "Corrija os campos destacados.", true);
    } else {
      mostrarResultado("Erro", "Resposta inesperada do servidor.", true);
    }
  } catch (erro) {
    mostrarResultado("Erro de conexão", "Não foi possível falar com o servidor.", true);
  } finally {
    botaoEnviar.disabled = false;
  }
}


formulario.addEventListener("submit", classificar);

formulario.querySelectorAll("[data-exemplo]").forEach((botao) => {
  botao.addEventListener("click", () => preencherExemplo(botao.dataset.exemplo));
});

formulario.addEventListener("reset", () => {
  limparErros();
  resultado.hidden = true;
});
