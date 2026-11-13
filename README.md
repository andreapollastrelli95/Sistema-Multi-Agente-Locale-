# Sistema multi-agente locale

Questo progetto crea un assistente che indirizza ogni richiesta all'agente più adatto e verifica la qualità della risposta prima di mostrarla.

- Funziona interamente in locale, senza usare servizi esterni a pagamento.
- Un agente decide chi deve gestire la richiesta.
- Un agente consulta i documenti presenti sul computer.
- Un agente è specializzato nella scrittura di codice Python.
- Un agente finale controlla e migliora la risposta generata.
- È possibile aggiungere documenti personali per effettuare ricerche sui propri contenuti.
- Il codice generato può essere mostrato oppure eseguito su richiesta.
- Sono disponibili comandi per visualizzare la cronologia, pulire lo schermo o uscire dal programma.
- Sono inclusi test per verificare il corretto funzionamento del sistema.
- È un progetto dimostrativo utile per studiare il funzionamento degli assistenti IA basati su più agenti.

## Flusso

```text
richiesta → router ─┬─ doc_agent ───┐
                    └─ coder_agent ─┴─ critic_agent → risposta
```

