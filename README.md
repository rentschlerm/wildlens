# Wildlens

Scan a plant with your phone and learn what it is, its local names, and what it's used for. Starts with a **Cebu, Philippines** region pack (168 plants); more regions can be added.

**Download the APK:** https://github.com/rentschlerm/wildlens/releases/latest/download/Wildlens.apk

## Setup on the phone

Scanning uses the free [Pl@ntNet API](https://my.plantnet.org/) (500 scans/day). Create a free account, copy the API key, and paste it in **Settings** in the app. The plant guide works offline without a key.

## How it's built

- `web/index.html` is the whole app (screens, scanning flow, and the inlined plant data).
- `regions/*.json` are the region packs. After editing one, run `python3 build.py` to inline it into `web/index.html`, then commit both.
- `android/` is a small WebView shell that adds camera/gallery photos and the Pl@ntNet upload. It ships a copy of `web/index.html` and downloads the newest one from `main` on launch, so updates arrive without reinstalling.
- GitHub Actions builds a signed APK and publishes it as the latest release whenever `android/` changes.

## Adding a region

Copy `regions/cebu.json` to e.g. `regions/bohol.json`, change `id`, `name`, `short`, `langs`, and the `species` list, then run `python3 build.py`.

Each species: `s` scientific name, `en` English, `ceb`/`tl` local names, `cat` categories (medicinal, food, tree, flower, weed, vine, coastal, grass), `org` (native, endemic, introduced), `part`, `uses`, `warn`, optional `doh` and `invasive`.

## Sources for the Cebu pack

- Miano et al., *Ethnobotanical Inventory and Assessment of Medically-Important Plant Roots in Cebu Island*, Asian Journal of Biodiversity
- Philippine Traditional Knowledge Digital Library on Health (tkdlph.com), Cebu entries
- Philippine DOH list of 10 approved herbal medicines

Plant information is for learning only and is not medical advice.
