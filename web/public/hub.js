// The aSTEP project sidebar, the same as in the hub (https://cs-astep02.srv.aau.dk/webapp), so you can
// get back to the hub and to the other groups' projects from this page.
// The project list comes from the hub (/webapp/groups.json, built from its groups.ts), so a new group
// shows up here without a change in this repo. If the hub cannot be reached, FALLBACK is shown.

// Our own entry in the hub's list. It links to this page instead of to the hub's redirect.
const OWN_URL = "/similar-trajectories/";

// On the server the hub is on the same host. Locally the links go to the server.
const HUB = location.hostname === "cs-astep02.srv.aau.dk" ? "" : "https://cs-astep02.srv.aau.dk";

const FALLBACK = {
  home: "/webapp",
  groups: [
    { name: "Road Network", href: "/webapp/road-network", external: false },
    { name: "Attribute Prediction", href: "/webapp/attribute-prediction", external: false },
    { name: "Similar Trajectory Retrieval", href: "/webapp/similar-trajectories", url: OWN_URL, external: true },
  ],
};

async function loadHubGroups() {
  try {
    const response = await fetch(`${HUB}/webapp/groups.json`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return await response.json();
  } catch {
    return FALLBACK;
  }
}

function renderHub({ home, groups }) {
  document.getElementById("hub-home").href = HUB + home;
  const list = document.getElementById("hub-groups");
  list.replaceChildren(...groups.map((group) => {
    const own = group.url === OWN_URL;
    const link = document.createElement("a");
    link.textContent = group.name;
    if (own) {
      link.href = "./";
      link.className = "active";
      link.setAttribute("aria-current", "page");
    } else {
      link.href = HUB + group.href;
      if (group.external) {
        const arrow = document.createElement("span");
        arrow.className = "external";
        arrow.textContent = "↗";
        arrow.setAttribute("aria-label", "(opens the group's own site)");
        link.append(arrow);
      }
    }
    const item = document.createElement("li");
    item.append(link);
    return item;
  }));
}

// Narrow screens: the sidebar is a top bar, and the project list a drop-down menu.
const hub = document.getElementById("hub");
const menuButton = document.getElementById("hub-menu");
function setMenu(open) {
  hub.classList.toggle("open", open);
  menuButton.setAttribute("aria-expanded", String(open));
  menuButton.textContent = open ? "Close" : "Menu";
}
menuButton.addEventListener("click", () => setMenu(!hub.classList.contains("open")));
document.addEventListener("keydown", (event) => event.key === "Escape" && setMenu(false));

renderHub(FALLBACK);
loadHubGroups().then(renderHub);
